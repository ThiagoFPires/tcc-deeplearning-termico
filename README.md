# DeepVision CADe: Classificação e Explicabilidade em Termografia Mamária com Deep Learning

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%20(RTX%205060)-76B900.svg?style=flat&logo=nvidia)](https://developer.nvidia.com/cuda-zone)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141.1-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?style=flat&logo=docker)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Trabalho de Conclusão de Curso (TCC)**  
> **Autor:** Thiago Freitas Pires (`contato.thiagofreitasp@gmail.com`)  
> **DeepVision CADe**: Sistema computacional de apoio à análise de padrões térmicos em termografia mamária utilizando **EfficientNet-B0**, **ResNet-50**, **Grad-CAM**, **Validação Cruzada 5-Fold** e **Docker**.


---

## 📌 Visão Geral do Projeto

Este projeto desenvolve uma solução completa e ponta-a-ponta para a análise e classificação de imagens de termografia mamária (Dataset **DMR-IR** — 149 pacientes e 2.979 termogramas).

O pipeline conta com:
1. **Modelagem Deep Learning**: Comparativo entre a arquitetura moderna **EfficientNet-B0** e a clássica **ResNet-50** com *Transfer Learning*.
2. **Validação por paciente**: divisão estratificada em nível de paciente e **validação cruzada em cinco dobras restrita aos 125 pacientes de desenvolvimento**, sem participação dos 24 pacientes do teste.
3. **Explicabilidade visual (Grad-CAM)**: inspeção qualitativa das regiões que influenciaram a classe predita, sem comprovação de correção clínica ou localização de lesão.
4. **Segmentação Automática de ROI**: Algoritmo de visão computacional para isolar a região torácica/mamária e remover ruídos de fundo.
5. **Auditoria e Persistência**: Banco de dados **SQLite** para histórico clínico de exames processados.
6. **Deploy Multiplataforma**: Execução nativa acelerada por GPU (NVIDIA RTX 5060) e containerização completa com **Docker**.

---

## 📊 Resultados Científicos

### 1. Teste independente com pacientes não usados no desenvolvimento

| Métrica de classificação / computacional | EfficientNet-B0 | ResNet-50 | Diferença |
| :--- | :---: | :---: | :---: |
| **Acurácia** | **93,54%** | 90,62% | **+2,92 p.p.** |
| **Sensibilidade** | **95,00%** | 92,86% | **+2,14 p.p.** |
| **Especificidade** | **91,50%** | 87,50% | **+4,00 p.p.** |
| **Precisão** | **93,99%** | 91,23% | **+2,76 p.p.** |
| **F1-Score** | **0,9449** | 0,9204 | **+0,0246** |
| **AUC-ROC** | **0,9865** | 0,9555 | **+0,0310** |
| **Parâmetros** | **4,01 milhões** | 23,51 milhões | **Redução de 82,94%** |
| **Tamanho dos pesos** | **15,3 MB** | 89,7 MB | **Redução de 74,4 MB** |
| **Latência média de inferência** | **11,90 ms** | **8,64 ms** | EfficientNet-B0 3,26 ms mais lenta no benchmark |

---

### 2. Validação cruzada estratificada em cinco dobras

A validação cruzada foi executada somente com os **125 pacientes de desenvolvimento** (treinamento e validação). Os **24 pacientes do teste independente foram excluídos de todas as dobras**. As métricas abaixo são em nível de imagem e os desvios são populacionais:

* **Acurácia média:** **96,92% ± 2,08 p.p.**
* **Sensibilidade média:** **96,59% ± 2,60 p.p.**
* **Especificidade média:** **97,45% ± 3,82 p.p.**
* **Precisão média:** **98,28% ± 2,46 p.p.**
* **F1-Score médio:** **0,9739 ± 0,0170**
* **AUC-ROC média:** **0,9916 ± 0,0081**

### 3. Benchmark de latência

Benchmark controlado em NVIDIA GeForce RTX 5060, com lote de uma imagem 224x224, precisão FP16, 50 execuções de aquecimento, 300 repetições e sincronização CUDA. O tempo mede somente a inferência do modelo, sem pré-processamento, Grad-CAM ou codificação de imagem:

* **EfficientNet-B0:** média de **11,90 ms**, mediana de 11,69 ms e percentil 95 de 13,12 ms.
* **ResNet-50:** média de **8,64 ms**, mediana de 8,55 ms e percentil 95 de 9,17 ms.

A vantagem computacional demonstrada pela EfficientNet-B0 é a compacidade do modelo. Ela não foi mais rápida que a ResNet-50 neste benchmark.

---

## 📁 Estrutura do Repositório

```text
tcc-deeplearning-termico/
├── classificador-termico/
│   ├── api/
│   │   ├── main.py                     # API FastAPI (Inferência, Grad-CAM e Histórico)
│   │   └── banco.py                    # Gerenciador do banco de dados SQLite
│   ├── interface/
│   │   ├── index.html                  # Interface Web Médica (CADe PACS)
│   │   ├── styles.css                  # Folha de estilos Dark Slate Hospitalar
│   │   └── app.js                      # Comunicação assíncrona, slider blend e histórico
│   ├── modelos_salvos/                 # Checkpoints treinados (.pth)
│   ├── treinamento/
│   │   ├── dataset.py                  # Dataloaders e Data Augmentation térmico
│   │   ├── modelos.py                  # Arquiteturas (EfficientNet-B0 e ResNet-50)
│   │   ├── metricas.py                 # Cálculo de matriz de confusão, F1, AUC
│   │   ├── treinar.py                  # Pipeline de treino com AMP CUDA
│   │   ├── validacao_cruzada.py        # Versão anterior, mantida apenas como histórico
│   │   ├── validacao_cruzada_sem_teste.py # Validação cruzada oficial, sem pacientes do teste
│   │   ├── benchmark_latencia.py       # Benchmark controlado de latência
│   │   ├── relatorios_correcao_banca/  # Resultados sanitizados da revisão da banca
│   │   ├── segmentador_roi.py          # Segmentação térmica de Região de Interesse
│   │   ├── gradcam.py                  # Explicabilidade visual Grad-CAM
│   │   └── relatorios/                 # Figuras em 300 DPI (ROC, Boxplots, Grad-CAM)
│   ├── Dockerfile                      # Imagem do container
│   ├── docker-compose.yml              # Orquestração do container
│   └── iniciar_sistema.bat             # Executável para Windows em 1 clique
├── docker-compose.yml                  # Compose na raiz do repositório
└── README.md                           # Documentação oficial
```

---

## 🚀 Como Executar o Projeto

### Opção 1: Execução com Docker (Recomendado para Deploy)
Com o Docker Desktop aberto, execute na raiz do projeto:
```bash
docker compose up -d
```
Acesse a aplicação no navegador:  
👉 **[http://localhost:8000/web/](http://localhost:8000/web/)**

---

### Opção 2: Execução Nativa no Windows (Aceleração Máxima na GPU)
Dê um duplo clique no arquivo:
```text
classificador-termico/iniciar_sistema.bat
```
A aplicação abrirá automaticamente:
* **Interface Web:** [http://127.0.0.1:3000/](http://127.0.0.1:3000/)
* **API Swagger / Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## ⚖️ Aviso Clínico (Medical Disclaimer)

> Esta ferramenta classifica padrões térmicos associados aos rótulos da base DMR-IR e não realiza diagnóstico clínico de câncer de mama. Seu uso é acadêmico e de apoio à análise computacional. Qualquer avaliação em saúde deve considerar história clínica, exame profissional e métodos diagnósticos consolidados.
