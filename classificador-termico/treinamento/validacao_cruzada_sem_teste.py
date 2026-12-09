"""Validacao cruzada em 5 dobras sem usar os pacientes do teste.

Coloque este arquivo em classificador-termico/treinamento, junto de
dataset.py, modelos.py, metricas.py, splits.json e da pasta dataset.
Depois execute, dentro dessa pasta:

    python validacao_cruzada_sem_teste.py

Diferenca para validacao_cruzada.py: este script le splits.json e usa
somente os pacientes de treino e validacao (125 no protocolo atual).
Os 24 pacientes de teste sao excluidos antes da criacao das dobras e
a exclusao e verificada por assercoes antes de qualquer treinamento.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn, optim
from torch.utils.data import DataLoader

from dataset import (
    TermografiaDataset,
    calcular_pesos_classe,
    obter_transformacoes_treino,
    obter_transformacoes_validacao,
)
from metricas import calcular_metricas_completas
from modelos import criar_modelo


BASE_DIR = Path(__file__).resolve().parent
EXTENSOES = {".png", ".jpg", ".jpeg", ".bmp"}


def definir_semente(semente: int) -> None:
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semente)


def carregar_pacientes(caminho_splits: Path) -> tuple[list[dict], list[dict]]:
    splits = json.loads(caminho_splits.read_text(encoding="utf-8"))
    desenvolvimento = splits["treino"]["pacientes"] + splits["validacao"]["pacientes"]
    teste = splits["teste"]["pacientes"]

    ids_desenvolvimento = [int(paciente["id"]) for paciente in desenvolvimento]
    ids_teste = [int(paciente["id"]) for paciente in teste]

    if len(ids_desenvolvimento) != len(set(ids_desenvolvimento)):
        raise ValueError("Ha pacientes repetidos entre treino e validacao.")
    if len(ids_teste) != len(set(ids_teste)):
        raise ValueError("Ha pacientes repetidos no conjunto de teste.")
    sobreposicao = sorted(set(ids_desenvolvimento) & set(ids_teste))
    if sobreposicao:
        raise ValueError(f"Pacientes do teste tambem estao no desenvolvimento: {sobreposicao}")

    normalizados = [
        {"id": int(paciente["id"]), "classe": int(paciente["classe"])}
        for paciente in desenvolvimento
    ]
    teste_normalizado = [
        {"id": int(paciente["id"]), "classe": int(paciente["classe"])}
        for paciente in teste
    ]
    return normalizados, teste_normalizado


def listar_arquivos_pacientes(dataset_dir: Path, pacientes: list[dict]) -> list[dict]:
    arquivos = []
    for paciente in pacientes:
        pasta_classe = "saudavel" if paciente["classe"] == 0 else "doente"
        pasta_paciente = dataset_dir / pasta_classe / str(paciente["id"])
        imagens = sorted(
            caminho
            for caminho in pasta_paciente.iterdir()
            if caminho.is_file() and caminho.suffix.lower() in EXTENSOES
        )
        if not imagens:
            raise FileNotFoundError(f"Nenhuma imagem encontrada em {pasta_paciente}")
        for imagem in imagens:
            arquivos.append(
                {
                    "paciente_id": paciente["id"],
                    "classe": paciente["classe"],
                    "arquivo": str(imagem),
                }
            )
    return arquivos


def treinar_epoca(modelo, loader, criterio, otimizador, scaler, dispositivo):
    modelo.train()
    perda_total = 0.0
    total = 0
    for imagens, rotulos, _ in loader:
        imagens = imagens.to(dispositivo, non_blocking=True)
        rotulos = rotulos.to(dispositivo, non_blocking=True)
        otimizador.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=dispositivo.type == "cuda"):
            saidas = modelo(imagens)
            perda = criterio(saidas, rotulos)
        if scaler is not None:
            scaler.scale(perda).backward()
            scaler.step(otimizador)
            scaler.update()
        else:
            perda.backward()
            otimizador.step()
        perda_total += perda.item() * len(rotulos)
        total += len(rotulos)
    return perda_total / total


def avaliar(modelo, loader, criterio, dispositivo):
    modelo.eval()
    perda_total = 0.0
    total = 0
    rotulos_reais: list[int] = []
    predicoes: list[int] = []
    probabilidades: list[float] = []
    pacientes: list[int] = []

    with torch.no_grad():
        for imagens, rotulos, ids_pacientes in loader:
            imagens = imagens.to(dispositivo, non_blocking=True)
            rotulos = rotulos.to(dispositivo, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=dispositivo.type == "cuda"):
                saidas = modelo(imagens)
                perda = criterio(saidas, rotulos)
            probabilidades_lote = torch.softmax(saidas.float(), dim=1)[:, 1]
            perda_total += perda.item() * len(rotulos)
            total += len(rotulos)
            rotulos_reais.extend(rotulos.cpu().tolist())
            predicoes.extend(torch.argmax(saidas, dim=1).cpu().tolist())
            probabilidades.extend(probabilidades_lote.cpu().tolist())
            pacientes.extend(int(paciente) for paciente in ids_pacientes)

    metricas = calcular_metricas_completas(rotulos_reais, predicoes, probabilidades)
    return perda_total / total, metricas, rotulos_reais, predicoes, probabilidades, pacientes


def executar_dobra(
    numero_dobra: int,
    pacientes_treino: list[dict],
    pacientes_validacao: list[dict],
    dataset_dir: Path,
    dispositivo: torch.device,
    epocas: int,
    paciencia: int,
    batch_size: int,
    semente: int,
) -> tuple[dict, list[dict]]:
    definir_semente(semente + numero_dobra)
    gerador = torch.Generator()
    gerador.manual_seed(semente + numero_dobra)

    dataset_treino = TermografiaDataset(
        str(dataset_dir), pacientes_treino, obter_transformacoes_treino()
    )
    dataset_validacao = TermografiaDataset(
        str(dataset_dir), pacientes_validacao, obter_transformacoes_validacao()
    )
    loader_treino = DataLoader(
        dataset_treino,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=dispositivo.type == "cuda",
        generator=gerador,
    )
    loader_validacao = DataLoader(
        dataset_validacao,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=dispositivo.type == "cuda",
    )

    pesos = calcular_pesos_classe(pacientes_treino, str(dataset_dir)).to(dispositivo)
    criterio = nn.CrossEntropyLoss(weight=pesos)
    modelo = criar_modelo("efficientnet_b0", num_classes=2, pretrained=True).to(dispositivo)
    otimizador = optim.AdamW(modelo.parameters(), lr=3e-4, weight_decay=1e-2)
    agendador = optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=epocas)
    scaler = torch.amp.GradScaler("cuda") if dispositivo.type == "cuda" else None

    melhor_f1 = -1.0
    melhor_epoca = 0
    melhor_estado = None
    epocas_sem_melhora = 0
    historico = []
    inicio = time.perf_counter()

    for epoca in range(1, epocas + 1):
        perda_treino = treinar_epoca(
            modelo, loader_treino, criterio, otimizador, scaler, dispositivo
        )
        perda_validacao, metricas, *_ = avaliar(
            modelo, loader_validacao, criterio, dispositivo
        )
        agendador.step()
        historico.append(
            {
                "epoca": epoca,
                "perda_treino": perda_treino,
                "perda_validacao": perda_validacao,
                **metricas,
            }
        )
        print(
            f"Dobra {numero_dobra}, epoca {epoca}/{epocas}: "
            f"F1 validacao {metricas['f1_score']:.4f}, "
            f"acuracia {metricas['acuracia'] * 100:.2f}%"
        )

        if metricas["f1_score"] > melhor_f1:
            melhor_f1 = metricas["f1_score"]
            melhor_epoca = epoca
            melhor_estado = copy.deepcopy(modelo.state_dict())
            epocas_sem_melhora = 0
        else:
            epocas_sem_melhora += 1
            if epocas_sem_melhora >= paciencia:
                print(f"Dobra {numero_dobra}: parada antecipada na epoca {epoca}.")
                break

    if melhor_estado is None:
        raise RuntimeError(f"Nenhum modelo foi selecionado na dobra {numero_dobra}.")
    modelo.load_state_dict(melhor_estado)
    _, metricas_finais, rotulos, predicoes, probabilidades, pacientes = avaliar(
        modelo, loader_validacao, criterio, dispositivo
    )
    arquivos = listar_arquivos_pacientes(dataset_dir, pacientes_validacao)
    if len(arquivos) != len(rotulos):
        raise RuntimeError(
            "A quantidade de arquivos nao coincide com a quantidade de predicoes "
            f"na dobra {numero_dobra}: {len(arquivos)} contra {len(rotulos)}."
        )

    predicoes_detalhadas = []
    for arquivo, rotulo, predicao, probabilidade, paciente in zip(
        arquivos, rotulos, predicoes, probabilidades, pacientes
    ):
        if arquivo["paciente_id"] != paciente or arquivo["classe"] != rotulo:
            raise RuntimeError("Ordem das predicoes nao coincide com os arquivos.")
        predicoes_detalhadas.append(
            {
                "dobra": numero_dobra,
                "paciente_id": paciente,
                "classe_real": rotulo,
                "classe_predita": predicao,
                "probabilidade_classe_1": probabilidade,
                "arquivo": arquivo["arquivo"],
            }
        )

    resultado = {
        "dobra": numero_dobra,
        "pacientes_treino": [paciente["id"] for paciente in pacientes_treino],
        "pacientes_validacao": [paciente["id"] for paciente in pacientes_validacao],
        "quantidade_pacientes_treino": len(pacientes_treino),
        "quantidade_pacientes_validacao": len(pacientes_validacao),
        "quantidade_imagens_treino": len(dataset_treino),
        "quantidade_imagens_validacao": len(dataset_validacao),
        "melhor_epoca": melhor_epoca,
        "tempo_segundos": time.perf_counter() - inicio,
        "metricas": metricas_finais,
        "historico": historico,
    }
    return resultado, predicoes_detalhadas


def resumir(dobras: list[dict]) -> dict:
    chaves = (
        "acuracia",
        "sensibilidade",
        "especificidade",
        "precisao",
        "f1_score",
        "auc_roc",
    )
    resumo = {}
    for chave in chaves:
        valores = np.array(
            [dobra["metricas"][chave] for dobra in dobras], dtype=float
        )
        resumo[chave] = {
            "valores_por_dobra": valores.tolist(),
            "media": float(np.mean(valores)),
            "desvio_padrao_populacional": float(np.std(valores, ddof=0)),
            "desvio_padrao_amostral": float(np.std(valores, ddof=1)),
        }
    return resumo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=BASE_DIR / "dataset")
    parser.add_argument("--splits", type=Path, default=BASE_DIR / "splits.json")
    parser.add_argument(
        "--saida-dir", type=Path, default=BASE_DIR / "relatorios_correcao_banca"
    )
    parser.add_argument("--epocas", type=int, default=15)
    parser.add_argument("--paciencia", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--semente", type=int, default=42)
    args = parser.parse_args()

    dataset_dir = args.dataset.resolve()
    caminho_splits = args.splits.resolve()
    saida_dir = args.saida_dir.resolve()
    saida_dir.mkdir(parents=True, exist_ok=True)

    pacientes_desenvolvimento, pacientes_teste = carregar_pacientes(caminho_splits)
    ids_teste = {paciente["id"] for paciente in pacientes_teste}
    print(
        f"Desenvolvimento: {len(pacientes_desenvolvimento)} pacientes. "
        f"Teste excluido: {len(pacientes_teste)} pacientes."
    )

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {dispositivo}")
    if dispositivo.type != "cuda":
        print("AVISO: CUDA nao encontrada. A execucao em CPU pode demorar bastante.")

    classes = np.array([paciente["classe"] for paciente in pacientes_desenvolvimento])
    divisor = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.semente)
    dobras = []
    todas_predicoes = []
    inicio_total = time.perf_counter()

    for numero_dobra, (indices_treino, indices_validacao) in enumerate(
        divisor.split(pacientes_desenvolvimento, classes), start=1
    ):
        pacientes_treino = [pacientes_desenvolvimento[i] for i in indices_treino]
        pacientes_validacao = [pacientes_desenvolvimento[i] for i in indices_validacao]
        ids_dobra = {paciente["id"] for paciente in pacientes_treino + pacientes_validacao}
        if ids_dobra & ids_teste:
            raise RuntimeError(f"Paciente do teste encontrado na dobra {numero_dobra}.")
        print(
            f"\nDobra {numero_dobra}/5: {len(pacientes_treino)} pacientes de treino, "
            f"{len(pacientes_validacao)} de validacao."
        )
        resultado, predicoes = executar_dobra(
            numero_dobra,
            pacientes_treino,
            pacientes_validacao,
            dataset_dir,
            dispositivo,
            args.epocas,
            args.paciencia,
            args.batch_size,
            args.semente,
        )
        dobras.append(resultado)
        todas_predicoes.extend(predicoes)

    relatorio = {
        "modelo": "efficientnet_b0",
        "protocolo": {
            "validacao_cruzada": "StratifiedKFold em nivel de paciente",
            "n_splits": 5,
            "semente_divisao": args.semente,
            "semente_treinamento_por_dobra": "semente_divisao + numero_da_dobra",
            "pacientes_desenvolvimento": len(pacientes_desenvolvimento),
            "pacientes_teste_excluidos": len(pacientes_teste),
            "ids_teste_excluidos": sorted(ids_teste),
            "epocas_maximas_por_dobra": args.epocas,
            "paciencia_early_stopping": args.paciencia,
            "criterio_selecao_epoca": "maior F1 de validacao da dobra",
            "batch_size": args.batch_size,
            "otimizador": "AdamW",
            "taxa_aprendizado": 3e-4,
            "weight_decay": 1e-2,
            "agendador": "CosineAnnealingLR",
            "fine_tuning": "backbone inteiro treinavel, sem camadas congeladas",
            "precisao_mista": dispositivo.type == "cuda",
            "metricas_em_nivel_de": "imagem",
        },
        "ambiente": {
            "sistema_operacional": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_torch": torch.version.cuda,
            "gpu": (
                torch.cuda.get_device_name(dispositivo)
                if dispositivo.type == "cuda"
                else None
            ),
        },
        "tempo_total_segundos": time.perf_counter() - inicio_total,
        "resumo": resumir(dobras),
        "dobras": dobras,
    }

    caminho_json = saida_dir / "validacao_cruzada_sem_teste.json"
    caminho_json.write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    caminho_csv = saida_dir / "validacao_cruzada_sem_teste_predicoes.csv"
    with caminho_csv.open("w", newline="", encoding="utf-8") as arquivo_csv:
        escritor = csv.DictWriter(
            arquivo_csv,
            fieldnames=[
                "dobra",
                "paciente_id",
                "classe_real",
                "classe_predita",
                "probabilidade_classe_1",
                "arquivo",
            ],
        )
        escritor.writeheader()
        escritor.writerows(todas_predicoes)

    print("\nResumo da validacao cruzada sem pacientes do teste:")
    for chave, valores in relatorio["resumo"].items():
        print(
            f"{chave}: media {valores['media']:.4f}, "
            f"desvio populacional {valores['desvio_padrao_populacional']:.4f}"
        )
    print(f"JSON salvo em: {caminho_json}")
    print(f"Predicoes salvas em: {caminho_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
