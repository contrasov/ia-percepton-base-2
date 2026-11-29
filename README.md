Próximos experimentos
Vamos começar alterando somente a taxa de aprendizado, como planejado.
Execução	Taxa de aprendizado	Batch size	Loss val.	Acurácia val.
01	0,05	100	0,0401	98,70%
02	0,025	100	—	—
03	0,08	100	—	—

A ideia é verificar duas hipóteses:
- 0,025: uma taxa menor pode proporcionar atualizações mais estáveis, reduzindo as oscilações observadas.
- 0,08: uma taxa maior pode acelerar a convergência e permitir que o modelo alcance resultados melhores dentro das 30 épocas.