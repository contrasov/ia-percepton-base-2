"""Avaliação final opcional da LeNet-5 no conjunto de teste MNIST."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from exercicios.modelos.lenet5 import LeNet5
from exercicios.projeto_pratico_02.dados import carregar_teste


def avaliar(pasta_execucao):
    pasta_execucao = pasta_execucao.resolve()
    with (pasta_execucao / "metricas_treinamento.json").open(encoding="utf-8") as arquivo:
        treinamento = json.load(arquivo)
    dispositivo = torch.device(treinamento["configuracao"]["dispositivo"])
    X_teste, y_teste = carregar_teste()
    imagens = torch.from_numpy(X_teste.reshape(-1, 1, 28, 28))
    imagens = F.pad(imagens, (2, 2, 2, 2), mode="constant", value=0)
    imagens = imagens.to(dispositivo)
    rotulos = torch.from_numpy(y_teste.astype(np.int64, copy=False)).to(dispositivo)

    modelo = LeNet5().to(dispositivo)
    pesos = torch.load(pasta_execucao / "melhores_pesos.pt", map_location=dispositivo, weights_only=True)
    modelo.load_state_dict(pesos)
    modelo.eval()

    if dispositivo.type == "cuda":
        torch.cuda.synchronize(dispositivo)
    inicio = perf_counter()
    with torch.no_grad():
        logits = modelo(imagens)
        previsoes = logits.argmax(dim=1)
    if dispositivo.type == "cuda":
        torch.cuda.synchronize(dispositivo)
    duracao_inferencia = perf_counter() - inicio

    funcao_perda = nn.CrossEntropyLoss()
    loss = funcao_perda(logits, rotulos).item()
    corretas = (previsoes == rotulos).sum().item()
    total = len(y_teste)

    resultado = {
        "amostras_teste": total,
        "loss": loss,
        "acuracia": corretas / total,
        "classificacoes_corretas": corretas,
        "quantidade_parametros": modelo.quantidade_parametros(),
        "tempo_inferencia_total_segundos": duracao_inferencia,
        "tempo_inferencia_por_digito_milissegundos": duracao_inferencia * 1000 / total,
        "epoca_avaliada": treinamento["melhor_epoca"],
        "dispositivo": str(dispositivo),
    }
    marca_tempo = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    caminho = pasta_execucao / f"avaliacao_teste_{marca_tempo}.json"
    sufixo = 1
    while caminho.exists():
        caminho = pasta_execucao / f"avaliacao_teste_{marca_tempo}_{sufixo}.json"
        sufixo += 1
    caminho.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Loss no teste: {resultado['loss']:.6f}")
    print(f"Acurácia no teste: {resultado['acuracia']:.2%} ({corretas}/{total})")
    print(f"Parâmetros treináveis: {resultado['quantidade_parametros']:,}")
    print(f"Inferência por dígito: {resultado['tempo_inferencia_por_digito_milissegundos']:.6f} ms")
    print(f"Avaliação salva em: {caminho}")


def main():
    parser = argparse.ArgumentParser(description="Avalia uma execução LeNet-5 no teste MNIST.")
    parser.add_argument("pasta_execucao", type=Path)
    avaliar(parser.parse_args().pasta_execucao)


if __name__ == "__main__":
    main()
