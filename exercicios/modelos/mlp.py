"""MLP didático implementado com NumPy e retropropagação manual."""

import numpy as np


class MLP:
    """Rede totalmente conectada com ReLU oculta e softmax na saída."""

    def __init__(self, entradas=784, ocultos=128, classes=10, taxa_aprendizado=0.1, epocas=20, seed=41):
        rng = np.random.default_rng(seed)
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas
        self.entradas = entradas
        self.ocultos = ocultos
        self.classes = classes
        self.W1 = rng.normal(0, np.sqrt(2 / entradas), (entradas, ocultos))
        self.b1 = np.zeros(ocultos)
        self.W2 = rng.normal(0, np.sqrt(2 / ocultos), (ocultos, classes))
        self.b2 = np.zeros(classes)

    def quantidade_parametros(self):
        """Retorna a quantidade de pesos e vieses treináveis."""
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def logits(self, X):
        oculto = np.maximum(0, X @ self.W1 + self.b1)
        return oculto @ self.W2 + self.b2

    def probabilidades(self, X):
        pontuacoes = self.logits(X)
        pontuacoes = pontuacoes - pontuacoes.max(axis=1, keepdims=True)
        exponenciais = np.exp(pontuacoes)
        return exponenciais / exponenciais.sum(axis=1, keepdims=True)

    def prever(self, X):
        return np.argmax(self.logits(X), axis=1)

    def metricas(self, X, y, tamanho_lote=1024):
        """Calcula entropia cruzada média e acurácia em lotes."""
        perda_total = 0.0
        acertos = 0
        for inicio in range(0, len(X), tamanho_lote):
            fim = inicio + tamanho_lote
            xb, yb = X[inicio:fim], y[inicio:fim]
            logits = self.logits(xb)
            logits_estaveis = logits - logits.max(axis=1, keepdims=True)
            log_soma_exp = np.log(np.exp(logits_estaveis).sum(axis=1))
            perda_total += np.sum(log_soma_exp - logits_estaveis[np.arange(len(yb)), yb])
            acertos += np.count_nonzero(np.argmax(logits, axis=1) == yb)
        return {
            "loss": float(perda_total / len(y)),
            "acuracia": float(acertos / len(y)),
        }

    def treinar_epoca(self, X, y, tamanho_lote, rng):
        """Executa uma época de SGD em minibatches com retropropagação manual."""
        ordem = rng.permutation(len(X))
        for inicio in range(0, len(X), tamanho_lote):
            indices = ordem[inicio:inicio + tamanho_lote]
            xb, yb = X[indices], y[indices]

            z1 = xb @ self.W1 + self.b1
            oculto = np.maximum(0, z1)
            logits = oculto @ self.W2 + self.b2
            logits -= logits.max(axis=1, keepdims=True)
            probabilidades = np.exp(logits)
            probabilidades /= probabilidades.sum(axis=1, keepdims=True)
            probabilidades[np.arange(len(yb)), yb] -= 1
            probabilidades /= len(yb)

            dW2 = oculto.T @ probabilidades
            db2 = probabilidades.sum(axis=0)
            dz1 = (probabilidades @ self.W2.T) * (z1 > 0)
            dW1 = xb.T @ dz1
            db1 = dz1.sum(axis=0)

            lr = self.taxa_aprendizado
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

    def treinar(self, X, y, epocas=None, tamanho_lote=128):
        """Treina por épocas e retorna a taxa de erro de cada uma."""
        total_epocas = self.epocas if epocas is None else epocas
        rng = np.random.default_rng(41)
        historico = []
        for epoca in range(total_epocas):
            self.treinar_epoca(X, y, tamanho_lote, rng)
            erro = float(np.mean(self.prever(X) != y))
            historico.append(erro)
            print(f"  Época {epoca + 1}/{total_epocas} — erro: {erro:.2%}")
        return historico

    def salvar_pesos(self, caminho):
        np.savez(caminho, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def carregar_pesos(self, caminho):
        with np.load(caminho) as pesos:
            self.W1 = pesos["W1"]
            self.b1 = pesos["b1"]
            self.W2 = pesos["W2"]
            self.b2 = pesos["b2"]
