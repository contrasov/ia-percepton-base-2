"""Treinamento do MLP e gravação de uma execução do PP02."""

from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from exercicios.projeto_pratico_02.dados import carregar_treino_validacao
from exercicios.modelos.mlp import MLP


RAIZ_PROJETO = Path(__file__).resolve().parents[2]

# Hiperparâmetros: edite estes valores antes de iniciar o treinamento.
TAXA_APRENDIZADO = 0.15
UNIDADES_OCULTAS = 128
TAMANHO_LOTE = 100
EPOCAS_MAXIMAS = 30
PACIENCIA = 5
SEMENTE = 41
PASTA_RESULTADOS = RAIZ_PROJETO / "resultados" / "pp02"


def criar_pasta_execucao(pasta_resultados):
    pasta_resultados.mkdir(parents=True, exist_ok=True)
    marca_tempo = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = pasta_resultados / f"execucao_{marca_tempo}"
    pasta = base
    sufixo = 1
    while pasta.exists():
        pasta = pasta_resultados / f"{base.name}_{sufixo}"
        sufixo += 1
    pasta.mkdir()
    return pasta


def salvar_graficos(historico, caminho):
    epocas = np.arange(1, len(historico) + 1)
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    eixos[0].plot(epocas, [item["treino"]["loss"] for item in historico], label="Treino")
    eixos[0].plot(epocas, [item["validacao"]["loss"] for item in historico], label="Validação")
    eixos[0].set(xlabel="Época", ylabel="Entropia cruzada", title="Perda")
    eixos[1].plot(epocas, [item["treino"]["acuracia"] for item in historico], label="Treino")
    eixos[1].plot(epocas, [item["validacao"]["acuracia"] for item in historico], label="Validação")
    eixos[1].set(xlabel="Época", ylabel="Acurácia", title="Acurácia", ylim=(0, 1))
    for eixo in eixos:
        eixo.grid(alpha=0.3)
        eixo.legend()
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def executar():
    X_treino, y_treino, X_validacao, y_validacao = carregar_treino_validacao(SEMENTE)
    modelo = MLP(ocultos=UNIDADES_OCULTAS, taxa_aprendizado=TAXA_APRENDIZADO, seed=SEMENTE)
    rng = np.random.default_rng(SEMENTE)
    historico = []
    melhor_loss = float("inf")
    melhor_epoca = 0
    melhores_pesos = None
    epocas_sem_melhora = 0

    inicio_treinamento = perf_counter()
    for epoca in range(1, EPOCAS_MAXIMAS + 1):
        modelo.treinar_epoca(X_treino, y_treino, TAMANHO_LOTE, rng)
        metricas_treino = modelo.metricas(X_treino, y_treino)
        metricas_validacao = modelo.metricas(X_validacao, y_validacao)
        historico.append({
            "epoca": epoca,
            "treino": metricas_treino,
            "validacao": metricas_validacao,
        })
        print(
            f"Época {epoca}/{EPOCAS_MAXIMAS} — "
            f"loss treino: {metricas_treino['loss']:.4f}, "
            f"validação: {metricas_validacao['loss']:.4f} — "
            f"acurácia treino: {metricas_treino['acuracia']:.2%}, "
            f"validação: {metricas_validacao['acuracia']:.2%}"
        )

        if metricas_validacao["loss"] < melhor_loss:
            melhor_loss = metricas_validacao["loss"]
            melhor_epoca = epoca
            melhores_pesos = tuple(peso.copy() for peso in (modelo.W1, modelo.b1, modelo.W2, modelo.b2))
            epocas_sem_melhora = 0
        else:
            epocas_sem_melhora += 1
            if epocas_sem_melhora >= PACIENCIA:
                print(f"Early stopping: sem melhora na validação por {PACIENCIA} épocas.")
                break

    tempo_total_treinamento = perf_counter() - inicio_treinamento
    modelo.W1, modelo.b1, modelo.W2, modelo.b2 = melhores_pesos
    pasta = criar_pasta_execucao(PASTA_RESULTADOS)
    modelo.salvar_pesos(pasta / "pesos.npz")
    configuracao = {
        "taxa_aprendizado": TAXA_APRENDIZADO,
        "unidades_ocultas": UNIDADES_OCULTAS,
        "tamanho_lote": TAMANHO_LOTE,
        "epocas_maximas": EPOCAS_MAXIMAS,
        "paciencia": PACIENCIA,
        "semente": SEMENTE,
        "amostras_treino": len(X_treino),
        "amostras_validacao": len(X_validacao),
    }
    metricas = {
        "configuracao": configuracao,
        "quantidade_parametros": modelo.quantidade_parametros(),
        "melhor_epoca": melhor_epoca,
        "epocas_executadas": len(historico),
        "tempo_total_treinamento_segundos": tempo_total_treinamento,
        "metricas_melhor_epoca": historico[melhor_epoca - 1],
        "historico": historico,
    }
    (pasta / "metricas_treinamento.json").write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    salvar_graficos(historico, pasta / "curvas.png")
    print(f"Tempo total de treinamento: {tempo_total_treinamento:.2f} s")
    print(f"Execução salva em: {pasta}")


def main():
    executar()


if __name__ == "__main__":
    main()
