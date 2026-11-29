"""Avaliação final opcional da LeNet-5 no conjunto de teste MNIST."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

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
    rotulos = torch.from_numpy(y_teste.astype("int64", copy=False))
    loader = DataLoader(TensorDataset(imagens, rotulos), batch_size=100, shuffle=False)

    modelo = LeNet5().to(dispositivo)
    pesos = torch.load(pasta_execucao / "melhores_pesos.pt", map_location=dispositivo, weights_only=True)
    modelo.load_state_dict(pesos)
    modelo.eval()
    funcao_perda = nn.CrossEntropyLoss(reduction="sum")
    perda_total = 0.0
    acertos = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            logits = modelo(xb)
            perda_total += funcao_perda(logits, yb).item()
            acertos += (logits.argmax(dim=1) == yb).sum().item()
            total += yb.size(0)

    resultado = {
        "amostras_teste": total,
        "loss": perda_total / total,
        "acuracia": acertos / total,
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
    print(f"Acurácia no teste: {resultado['acuracia']:.2%}")
    print(f"Avaliação salva em: {caminho}")


def main():
    parser = argparse.ArgumentParser(description="Avalia uma execução LeNet-5 no teste MNIST.")
    parser.add_argument("pasta_execucao", type=Path)
    avaliar(parser.parse_args().pasta_execucao)


if __name__ == "__main__":
    main()
