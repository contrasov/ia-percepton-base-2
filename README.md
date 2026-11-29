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

O módulo `exercicios/projeto_pratico_02/visao_computacional.py` segmenta e reconhece dígitos escritos à mão. Edite `FONTE` para usar `0` na webcam ou um caminho para imagem/vídeo e execute:

```bash
uv run python -m exercicios.projeto_pratico_02.visao_computacional
```

A ROI é selecionada com o mouse uma vez; no processamento de imagem estática, vídeo e webcam, a mesma função `processar_quadro` executa o pipeline e retorna candidatos, componentes rejeitados, sequências por linha e tempos das etapas. Na janela de seleção, arraste a área escrita e confirme com ENTER/SPACE; `c` cancela. Se cancelar, usa `ROI_FIXA` quando configurada ou o quadro completo. Para evitar a janela interativa, defina `ROI_INTERATIVA = False` e, opcionalmente, configure `ROI_FIXA = (x, y, largura, altura)`. Em sessão Wayland com `DISPLAY`, o módulo seleciona XWayland (`xcb`) quando necessário, pois o wheel do OpenCV pode não incluir o plugin Wayland.

Os candidatos incluem recortes `float32` de 28 × 28 no intervalo `[0,1]`, bounding boxes `(x, y, largura, altura)` relativas ao quadro original, linha e ordem de leitura (ambas começando em zero), IDs dos componentes de origem e, após a classificação, dígito e confiança. A configuração `MODELO` seleciona `"mlp"`, `"lenet5"` ou `"cnn"`; `CHECKPOINTS` associa cada modelo a um caminho explícito. O padrão é a CNN com augmentation de `resultados/pp02/cnn/execucao_20261129T194718Z`. Os recortes são classificados em lote; a MLP recebe vetores de 784 elementos, CNN recebe imagens 28 × 28 e LeNet-5 recebe imagens 32 × 32 com padding. Os pesos são carregados uma vez antes da captura. A janela mostra a sequência por linha, dígito/confiança e bounding box, FPS, tempo de inferência e contagens dos componentes aceitos e rejeitados. `LIMIAR_ACEITACAO` configura o limiar manual de Chow (padrão 0,95); os componentes abaixo dele aparecem como `?` em laranja, enquanto rejeições geométricas aparecem em vermelho. Na webcam e em vídeos, `f` congela/retoma o frame, `t` alterna Otsu/adaptativo e `q` encerra. Em imagens estáticas, `t` reprocessa a mesma imagem com o outro limiar.

O pipeline básico começa com Gaussian Blur 5 × 5, Otsu com `THRESH_BINARY_INV` e fechamento retangular 3 × 3. `METODO_LIMIAR` ou a tecla `t` alternam entre Otsu e limiarização adaptativa; ambas produzem fundo preto e traços brancos. Os filtros de área, largura, altura, proporção e ocupação da ROI rejeitam ruído e caixas excessivas. A união conservadora de fragmentos ocorre antes dos filtros mínimos e confere alinhamento, sobreposição horizontal, distância e tamanho final do grupo. A divisão por vales continua desativada por padrão (`DIVIDIR_COMPONENTES_ATIVO`). `DEPURACAO` apresenta cinza pré-processada, binarização, componentes brutos, componentes filtrados e recortes finais enviados ao modelo, com as contagens de cada etapa. `avaliar_limiares_chow` compara cobertura e rejeições em recortes válidos rotulados e recortes intrusos; recebe uma função de pontuação para aplicar a fórmula definida pelo trabalho.

Para executar as verificações sintéticas (quadro vazio, ruído, polaridade dos limiares, ROI, alternância entre split habilitado/desabilitado e linhas):

```bash
uv run python -m unittest exercicios.projeto_pratico_02.test_visao_computacional
```
