"""Mede a acurácia do MLP em dígitos MNIST transladados."""

from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from exercicios.modelos.mlp import MLP
from exercicios.projeto_pratico_02.dados import RAIZ_PROJETO, carregar_teste
from exercicios.transformacoes_imagem import deslocar_imagens


# Edite esta linha para avaliar outra execução já treinada.
PASTA_EXECUCAO = RAIZ_PROJETO / "resultados" / "pp02" / "execucao_20261128T223328Z"
ACURACIA_BASELINE_ESPERADA = 0.9794
DIRECOES = ("cima", "baixo", "esquerda", "direita")
MAGNITUDES = range(1, 7)


def criar_pasta_experimento(pasta_execucao):
    marca_tempo = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = pasta_execucao / f"experimento_deslocamento_{marca_tempo}"
    pasta = base
    sufixo = 1
    while pasta.exists():
        pasta = pasta_execucao / f"{base.name}_{sufixo}"
        sufixo += 1
    pasta.mkdir()
    return pasta


def calcular_acuracia(modelo, imagens, rotulos):
    previsoes = modelo.prever(imagens.reshape(len(imagens), -1))
    return float(np.mean(previsoes == rotulos))


def carregar_modelo(pasta_execucao):
    with (pasta_execucao / "metricas_treinamento.json").open(encoding="utf-8") as arquivo:
        treinamento = json.load(arquivo)
    configuracao = treinamento["configuracao"]
    modelo = MLP(
        ocultos=configuracao["unidades_ocultas"],
        taxa_aprendizado=configuracao["taxa_aprendizado"],
        seed=configuracao["semente"],
    )
    modelo.carregar_pesos(pasta_execucao / "pesos.npz")
    return modelo


def acuracia_avaliacao_salva(pasta_execucao):
    arquivos = sorted(pasta_execucao.glob("avaliacao_teste_*.json"))
    if not arquivos:
        return None
    with arquivos[-1].open(encoding="utf-8") as arquivo:
        return float(json.load(arquivo)["acuracia"])


def salvar_graficos(resultados, pasta_saida):
    deslocamentos = [item["deslocamento_pixels"] for item in resultados]

    fig, eixo = plt.subplots(figsize=(8, 5))
    for direcao in DIRECOES:
        acuracias = [item["acuracia_por_direcao"][direcao] * 100 for item in resultados]
        eixo.plot(deslocamentos, acuracias, marker="o", label=direcao.capitalize())
    eixo.set(
        xlabel="Deslocamento (pixels)", ylabel="Acurácia (%)",
        title="Acurácia por direção do deslocamento", xticks=deslocamentos,
    )
    eixo.set_ylim(0, 100)
    eixo.grid(alpha=0.3)
    eixo.legend()
    fig.tight_layout()
    fig.savefig(pasta_saida / "acuracia_por_direcao.png", dpi=150)
    plt.close(fig)

    medias = [item["acuracia_media"] * 100 for item in resultados]
    fig, eixo = plt.subplots(figsize=(8, 5))
    eixo.plot(deslocamentos, medias, marker="o", color="#2563eb")
    eixo.set(
        xlabel="Deslocamento (pixels)", ylabel="Acurácia média (%)",
        title="Acurácia média das quatro direções", xticks=deslocamentos,
    )
    eixo.set_ylim(0, 100)
    eixo.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(pasta_saida / "acuracia_media_por_deslocamento.png", dpi=150)
    plt.close(fig)


def executar():
    pasta_execucao = PASTA_EXECUCAO.resolve()
    modelo = carregar_modelo(pasta_execucao)
    X_teste, y_teste = carregar_teste()
    imagens = X_teste.reshape(-1, 28, 28)

    baseline = calcular_acuracia(modelo, imagens, y_teste)
    acuracia_salva = acuracia_avaliacao_salva(pasta_execucao)
    confere_esperado = bool(np.isclose(baseline, ACURACIA_BASELINE_ESPERADA, atol=1e-12))
    confere_salvo = (
        None if acuracia_salva is None
        else bool(np.isclose(baseline, acuracia_salva, atol=1e-12))
    )
    print(f"Baseline calculado: {baseline:.2%} (esperado: {ACURACIA_BASELINE_ESPERADA:.2%})")
    print(f"Baseline confere com o valor esperado: {'sim' if confere_esperado else 'não'}")
    if acuracia_salva is not None:
        print(f"Baseline da avaliação salva: {acuracia_salva:.2%} — confere: {'sim' if confere_salvo else 'não'}")

    resultados = [{
        "deslocamento_pixels": 0,
        "acuracia_por_direcao": {direcao: baseline for direcao in DIRECOES},
        "acuracia_media": baseline,
    }]
    for pixels in MAGNITUDES:
        por_direcao = {}
        for direcao in DIRECOES:
            deslocadas = deslocar_imagens(imagens, pixels, direcao)
            por_direcao[direcao] = calcular_acuracia(modelo, deslocadas, y_teste)
            print(f"{pixels} px {direcao}: {por_direcao[direcao]:.2%}")
        resultados.append({
            "deslocamento_pixels": pixels,
            "acuracia_por_direcao": por_direcao,
            "acuracia_media": float(np.mean(list(por_direcao.values()))),
        })

    pasta_saida = criar_pasta_experimento(pasta_execucao)
    dados = {
        "execucao_modelo": str(pasta_execucao),
        "amostras_teste": len(y_teste),
        "acuracia_baseline_esperada": ACURACIA_BASELINE_ESPERADA,
        "acuracia_baseline_calculada": baseline,
        "acuracia_baseline_avaliacao_salva": acuracia_salva,
        "baseline_confere_valor_esperado": confere_esperado,
        "baseline_confere_avaliacao_salva": confere_salvo,
        "direcoes": list(DIRECOES),
        "resultados": resultados,
    }
    (pasta_saida / "resultados_deslocamento.json").write_text(
        json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    salvar_graficos(resultados, pasta_saida)
    print(f"Resultados salvos em: {pasta_saida}")


if __name__ == "__main__":
    executar()
