Próximos experimentos
Vamos começar alterando somente a taxa de aprendizado, como planejado.
Execução	Taxa de aprendizado	Batch size	Loss val.	Acurácia val.
01	0,05	100	0,0401	98,70%
02	0,025	100	—	—
03	0,08	100	—	—

A ideia é verificar duas hipóteses:
- 0,025: uma taxa menor pode proporcionar atualizações mais estáveis, reduzindo as oscilações observadas.
- 0,08: uma taxa maior pode acelerar a convergência e permitir que o modelo alcance resultados melhores dentro das 30 épocas.

## CNN própria do PP02

A CNN própria usa três convoluções com ReLU, dois Max Poolings, Global Average Pooling e uma camada linear de saída. Ela recebe as imagens MNIST de 28 × 28 diretamente, sem padding externo, e tem 9.950 parâmetros treináveis. O treinamento usa o mesmo particionador e normalização da LeNet-5, CrossEntropyLoss, SGD sem momentum e early stopping pela validação. Os resultados ficam em `resultados/pp02/cnn/`, separados dos resultados do MLP e da LeNet-5.

O augmentation é controlado por `AUGMENTACAO_ATIVA` e pelos valores de probabilidade/intensidade em `CONFIGURACAO_AUGMENTACAO`, no início do arquivo de treinamento. A configuração inicial usa transformações afins, deformação elástica, erosão, dilatação, desfoque gaussiano e ruído gaussiano em intensidades moderadas. As transformações são aplicadas somente aos minibatches de treino; validação e métricas de treino usam imagens limpas. Cada execução salva a configuração aplicada e uma comparação visual de exemplos originais e transformados. A semente `41` também controla os parâmetros aleatórios das transformações.

Os hiperparâmetros (`TAXA_APRENDIZADO = 0.10`, `TAMANHO_LOTE = 50`, `EPOCAS_MAXIMAS = 30`, `PACIENCIA = 5` e `SEMENTE = 41`) são editáveis no início de `exercicios/projeto_pratico_02/treinamento_cnn.py`. Para iniciar o treinamento completo:

```bash
uv run python -m exercicios.projeto_pratico_02.treinamento_cnn
```

A avaliação final permanece separada do treinamento:

```bash
uv run python -m exercicios.projeto_pratico_02.avaliacao_final_cnn resultados/pp02/cnn/PASTA_DA_EXECUCAO
```

## Pipeline de visão computacional

O módulo `exercicios/projeto_pratico_02/visao_computacional.py` prepara candidatos escritos em um quadro sem classificá-los. Edite `FONTE` para usar `0` na webcam ou um caminho para imagem/vídeo e execute:

```bash
uv run python -m exercicios.projeto_pratico_02.visao_computacional
```

A ROI é selecionada com o mouse uma vez; no processamento de imagem estática, vídeo e webcam, a mesma função `processar_quadro` executa o pipeline e retorna os candidatos, os componentes rejeitados e os tempos das etapas. Em sessão Wayland, o módulo seleciona XWayland (`xcb`) quando há `DISPLAY`, pois o wheel do OpenCV não inclui o plugin Wayland. Na janela de seleção, arraste a ROI e confirme com ENTER/SPACE; `c` cancela. Se cancelar, usa `ROI_FIXA` quando configurada ou o quadro completo. Para evitar qualquer janela interativa, defina `ROI_INTERATIVA = False` e, opcionalmente, configure `ROI_FIXA = (x, y, largura, altura)`.

Os candidatos incluem recortes `float32` de 28 × 28 no intervalo `[0,1]`, bounding boxes `(x, y, largura, altura)` relativas ao quadro original, linha e ordem de leitura (ambas começando em zero) e IDs dos componentes de origem. A imagem é binarizada por Otsu ou limiarização adaptativa (`METODO_LIMIAR`) e a polaridade é escolhida em `POLARIDADE`: `escuro` para tinta escura, `claro` para tinta clara ou `auto` para inferência pela área de primeiro plano. Suavização, operações morfológicas, limites de área/proporção/altura, folga e sobreposição para unir fragmentos e limiar dos vales de projeção também são configuráveis no início do módulo. `DEPURACAO` mostra a ROI, a binarização, candidatos e rejeitados e recortes; pressione `q` para encerrar webcam/vídeo. O dicionário `tempos` registra ROI, pré-processamento, morfologia, componentes, agrupamento/normalização e total em segundos.

Os filtros geométricos são intencionalmente conservadores: área muito pequena tende a ser ruído, enquanto formatos plausíveis são mantidos como candidatos, incluindo símbolos que poderão ser rejeitados depois por Chow. A união exige sobreposição horizontal significativa e pequena distância vertical para reduzir a mistura de caracteres vizinhos. Componentes largos são divididos somente em vales verticais de baixa ocupação; quando a divisão não é plausível, o componente é guardado em `rejeitados` com o motivo. A normalização redimensiona o maior lado para 20 pixels e translada o recorte pelo centro de massa, seguindo o padrão MNIST.

Para executar as verificações sintéticas (quadro vazio, mancha residual, símbolo intruso, ROI e ordem de leitura):

```bash
uv run python -m unittest exercicios.projeto_pratico_02.test_visao_computacional
```
