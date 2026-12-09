"""Benchmark reproduzivel de latencia para EfficientNet-B0 e ResNet-50.

Mede somente a inferencia do modelo, com lote de uma imagem 224x224.
Nao inclui leitura de arquivo, pre-processamento, Grad-CAM, overlay,
codificacao PNG nem comunicacao com a API.

Exemplo, a partir de classificador-termico/treinamento:
    python benchmark_latencia.py

Os checkpoints sao procurados automaticamente em ../modelos_salvos.
Tambem e possivel informar os caminhos:
    python benchmark_latencia.py --efficientnet CAMINHO.pth --resnet CAMINHO.pth
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torchvision import models


def criar_modelo(nome: str) -> nn.Module:
    if nome == "efficientnet_b0":
        modelo = models.efficientnet_b0(weights=None)
        entrada = modelo.classifier[1].in_features
        modelo.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(entrada, 2))
        return modelo
    if nome == "resnet50":
        modelo = models.resnet50(weights=None)
        entrada = modelo.fc.in_features
        modelo.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(entrada, 2))
        return modelo
    raise ValueError(f"Modelo desconhecido: {nome}")


def extrair_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for chave in ("model_state_dict", "state_dict", "modelo", "model"):
            if chave in checkpoint and isinstance(checkpoint[chave], dict):
                checkpoint = checkpoint[chave]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint nao contem um state_dict reconhecivel.")
    return {
        chave.removeprefix("module."): valor
        for chave, valor in checkpoint.items()
        if torch.is_tensor(valor)
    }


def carregar_modelo(nome: str, caminho: Path, dispositivo: torch.device) -> nn.Module:
    modelo = criar_modelo(nome)
    try:
        checkpoint = torch.load(caminho, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(caminho, map_location="cpu")
    state_dict = extrair_state_dict(checkpoint)
    incompatibilidades = modelo.load_state_dict(state_dict, strict=False)
    if incompatibilidades.missing_keys or incompatibilidades.unexpected_keys:
        raise RuntimeError(
            "Checkpoint incompativel com a arquitetura esperada.\n"
            f"Chaves ausentes: {incompatibilidades.missing_keys}\n"
            f"Chaves inesperadas: {incompatibilidades.unexpected_keys}"
        )
    return modelo.to(dispositivo).eval()


def localizar_checkpoint(pasta: Path, termos: tuple[str, ...]) -> Path:
    candidatos = [
        caminho
        for caminho in pasta.rglob("*.pth")
        if any(termo in caminho.name.lower() for termo in termos)
    ]
    if not candidatos:
        raise FileNotFoundError(
            f"Nenhum checkpoint contendo {termos} foi encontrado em {pasta}."
        )
    if len(candidatos) > 1:
        lista = "\n".join(str(caminho) for caminho in candidatos)
        raise RuntimeError(
            "Mais de um checkpoint candidato foi encontrado. "
            f"Informe o caminho manualmente.\n{lista}"
        )
    return candidatos[0]


def percentil(valores: list[float], percentual: float) -> float:
    ordenados = sorted(valores)
    posicao = (len(ordenados) - 1) * percentual
    inferior = int(posicao)
    superior = min(inferior + 1, len(ordenados) - 1)
    fracao = posicao - inferior
    return ordenados[inferior] * (1 - fracao) + ordenados[superior] * fracao


def medir(
    modelo: nn.Module,
    entrada: torch.Tensor,
    dispositivo: torch.device,
    aquecimento: int,
    repeticoes: int,
    precisao: str,
) -> dict:
    usar_fp16 = precisao == "fp16" and dispositivo.type == "cuda"

    def inferir() -> None:
        with torch.inference_mode():
            if usar_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    modelo(entrada)
            else:
                modelo(entrada)

    for _ in range(aquecimento):
        inferir()
    if dispositivo.type == "cuda":
        torch.cuda.synchronize(dispositivo)

    tempos_ms: list[float] = []
    for _ in range(repeticoes):
        if dispositivo.type == "cuda":
            torch.cuda.synchronize(dispositivo)
        inicio = time.perf_counter()
        inferir()
        if dispositivo.type == "cuda":
            torch.cuda.synchronize(dispositivo)
        tempos_ms.append((time.perf_counter() - inicio) * 1000)

    return {
        "media_ms": statistics.fmean(tempos_ms),
        "mediana_ms": statistics.median(tempos_ms),
        "desvio_padrao_ms": statistics.pstdev(tempos_ms),
        "minimo_ms": min(tempos_ms),
        "maximo_ms": max(tempos_ms),
        "p95_ms": percentil(tempos_ms, 0.95),
        "tempos_ms": tempos_ms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efficientnet", type=Path)
    parser.add_argument("--resnet", type=Path)
    parser.add_argument("--pasta-checkpoints", type=Path)
    parser.add_argument("--aquecimento", type=int, default=50)
    parser.add_argument("--repeticoes", type=int, default=300)
    parser.add_argument("--precisao", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--saida", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERRO: CUDA nao esta disponivel. Rode na maquina com a RTX 5060.")
        return 1

    pasta_script = Path(__file__).resolve().parent
    pasta_checkpoints = (
        args.pasta_checkpoints or pasta_script.parent / "modelos_salvos"
    ).resolve()
    caminho_efficientnet = (
        args.efficientnet
        or localizar_checkpoint(pasta_checkpoints, ("efficientnet", "efficient_net"))
    ).resolve()
    caminho_resnet = (
        args.resnet or localizar_checkpoint(pasta_checkpoints, ("resnet",))
    ).resolve()
    saida = (
        args.saida
        or pasta_script / "relatorios_correcao_banca" / "benchmark_latencia.json"
    ).resolve()
    saida.parent.mkdir(parents=True, exist_ok=True)

    dispositivo = torch.device("cuda:0")
    torch.manual_seed(42)
    entrada = torch.randn(1, 3, 224, 224, device=dispositivo)

    resultado = {
        "protocolo": {
            "escopo": "somente inferencia do modelo",
            "inclui_preprocessamento": False,
            "inclui_gradcam": False,
            "batch_size": 1,
            "entrada": [1, 3, 224, 224],
            "precisao": args.precisao,
            "aquecimento": args.aquecimento,
            "repeticoes": args.repeticoes,
            "sincronizacao_cuda": True,
            "cronometro": "time.perf_counter",
        },
        "ambiente": {
            "sistema_operacional": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_torch": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(dispositivo),
            "capacidade_cuda": list(torch.cuda.get_device_capability(dispositivo)),
            "cudnn": torch.backends.cudnn.version(),
        },
        "modelos": {},
    }

    for nome, caminho in (
        ("efficientnet_b0", caminho_efficientnet),
        ("resnet50", caminho_resnet),
    ):
        print(f"Medindo {nome}: {caminho}")
        modelo = carregar_modelo(nome, caminho, dispositivo)
        metricas = medir(
            modelo,
            entrada,
            dispositivo,
            args.aquecimento,
            args.repeticoes,
            args.precisao,
        )
        resultado["modelos"][nome] = {
            "checkpoint": str(caminho),
            "parametros": sum(parametro.numel() for parametro in modelo.parameters()),
            **metricas,
        }
        print(
            f"  media {metricas['media_ms']:.3f} ms | "
            f"mediana {metricas['mediana_ms']:.3f} ms | "
            f"desvio {metricas['desvio_padrao_ms']:.3f} ms | "
            f"p95 {metricas['p95_ms']:.3f} ms"
        )
        del modelo
        torch.cuda.empty_cache()

    saida.write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Resultado salvo em: {saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
