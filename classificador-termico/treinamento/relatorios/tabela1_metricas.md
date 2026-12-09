# Tabela de desempenho no conjunto de teste independente

| Métrica de classificação / computacional | EfficientNet-B0 | ResNet-50 | Diferença | Interpretação |
| :--- | :---: | :---: | :---: | :--- |
| **Acurácia** | **93,54%** | 90,62% | **+2,92 p.p.** | Maior proporção de acertos nas imagens do teste |
| **Sensibilidade** | **95,00%** | 92,86% | **+2,14 p.p.** | Menos imagens da classe positiva classificadas como saudáveis |
| **Especificidade** | **91,50%** | 87,50% | **+4,00 p.p.** | Menos imagens saudáveis classificadas como alteradas |
| **Precisão** | **93,99%** | 91,23% | **+2,76 p.p.** | Maior proporção de acertos entre as predições positivas |
| **F1-Score** | **0,9449** | 0,9204 | **+0,0246** | Equilíbrio entre precisão e sensibilidade no teste |
| **AUC-ROC** | **0,9865** | 0,9555 | **+0,0310** | Maior discriminação ao longo dos limiares avaliados |
| **Parâmetros** | **4,01 milhões** | 23,51 milhões | **Redução de 82,94%** | Modelo substancialmente menor |
| **Tamanho dos pesos** | **15,3 MB** | 89,7 MB | **Redução de 74,4 MB** | Menor armazenamento |
| **Latência média de inferência** | **11,90 ms** | **8,64 ms** | EfficientNet-B0 3,26 ms mais lenta | Benchmark FP16, lote de uma imagem, RTX 5060 |

As métricas de classificação foram calculadas em nível de imagem. A latência mede somente a inferência do modelo, sem pré-processamento, Grad-CAM ou codificação de imagem.
