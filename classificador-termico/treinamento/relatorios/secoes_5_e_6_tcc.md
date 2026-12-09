# Resultados e considerações finais do TCC

Este arquivo resume os resultados corrigidos após o retorno da banca. A versão completa e oficial é o documento revisado do TCC.

## Protocolo

O subconjunto da base DMR-IR contém 149 pacientes e 2.979 imagens, particionados em nível de paciente. O conjunto de desenvolvimento reúne 125 pacientes de treinamento e validação. O teste independente reúne 24 pacientes e 480 imagens.

A validação cruzada estratificada em cinco dobras foi executada somente com os 125 pacientes de desenvolvimento. Os 24 pacientes do teste não participaram das dobras, da seleção de época ou do treinamento principal.

## Validação cruzada

Resultados da EfficientNet-B0 em nível de imagem, com desvio padrão populacional:

- Acurácia: 96,92% ± 2,08 p.p.
- Sensibilidade: 96,59% ± 2,60 p.p.
- Especificidade: 97,45% ± 3,82 p.p.
- Precisão: 98,28% ± 2,46 p.p.
- F1-Score: 0,9739 ± 0,0170
- AUC-ROC: 0,9916 ± 0,0081

## Teste independente

No teste com 480 imagens, a EfficientNet-B0 obteve acurácia de 93,54%, sensibilidade de 95,00%, especificidade de 91,50%, precisão de 93,99%, F1-Score de 0,9449 e AUC-ROC de 0,9865. A ResNet-50 obteve acurácia de 90,62%, sensibilidade de 92,86%, especificidade de 87,50%, precisão de 91,23%, F1-Score de 0,9204 e AUC-ROC de 0,9555.

As métricas são em nível de imagem, não por paciente. Não foi definida uma regra de agregação das predições por paciente e não foi realizada validação externa em outra base.

## Latência

Em benchmark controlado na RTX 5060, com FP16, lote de uma imagem, 50 execuções de aquecimento e 300 repetições, a latência média de inferência isolada foi de 11,90 ms para a EfficientNet-B0 e de 8,64 ms para a ResNet-50. A EfficientNet-B0 apresentou vantagem em número de parâmetros e tamanho dos pesos, mas não em latência neste protocolo.

## Interpretação

O sistema classifica padrões térmicos associados aos rótulos da base DMR-IR. Ele não realiza diagnóstico clínico de câncer de mama. Os mapas Grad-CAM foram calculados em relação à classe predita e devem ser interpretados apenas como inspeção qualitativa das regiões influentes na predição.
