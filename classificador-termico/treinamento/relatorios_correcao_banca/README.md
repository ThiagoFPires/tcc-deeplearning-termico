# Resultados da correção solicitada pela banca

Esta pasta contém os resultados sanitizados usados na revisão do TCC.

## Arquivos

- `validacao_cruzada_sem_teste.json`: protocolo, ambiente, métricas por dobra e resumo da validação cruzada restrita aos 125 pacientes de desenvolvimento.
- `validacao_cruzada_sem_teste_predicoes.csv`: 2.499 predições de validação, com dobra, paciente, classe de referência, classe predita, probabilidade e caminho relativo da imagem.
- `benchmark_latencia.json`: protocolo, ambiente e tempos individuais do benchmark de latência.

## Protocolo resumido

A validação cruzada usou StratifiedKFold em nível de paciente, cinco dobras, semente 42, no máximo 15 épocas por dobra e seleção da época pelo maior F1 da dobra de validação. Os 24 pacientes do teste independente foram excluídos.

O benchmark mediu somente a inferência do modelo em GPU NVIDIA GeForce RTX 5060, com FP16, lote de uma imagem 224x224, 50 execuções de aquecimento, 300 repetições e sincronização CUDA.

## Reprodução

Na pasta `classificador-termico/treinamento`, com o ambiente Python do projeto ativado:

```powershell
python validacao_cruzada_sem_teste.py
python benchmark_latencia.py
```

Os caminhos locais da máquina de execução foram removidos dos arquivos publicados.
