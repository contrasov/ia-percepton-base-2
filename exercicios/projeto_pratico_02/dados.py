"""Carregamento e separação reproduzível do MNIST para o PP02."""

from pathlib import Path

import numpy as np


RAIZ_PROJETO = Path(__file__).resolve().parents[2]
ARQUIVO_MNIST = RAIZ_PROJETO / "dados" / "mnist.npz"
SEMENTE_PADRAO = 41


def carregar_treino_validacao(semente=SEMENTE_PADRAO):
    """Carrega apenas os 60 mil exemplos de treino e separa 55 mil/5 mil."""
    with np.load(ARQUIVO_MNIST) as arquivo:
        X = arquivo["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
        y = arquivo["y_train"].astype(np.int64)

    indices = np.random.default_rng(semente).permutation(len(X))
    indices_treino = indices[:55_000]
    indices_validacao = indices[55_000:60_000]
    return (
        X[indices_treino], y[indices_treino],
        X[indices_validacao], y[indices_validacao],
    )


def carregar_teste():
    """Carrega os 10 mil exemplos de teste; chamar somente na avaliação final."""
    with np.load(ARQUIVO_MNIST) as arquivo:
        X = arquivo["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
        y = arquivo["y_test"].astype(np.int64)
    return X, y
