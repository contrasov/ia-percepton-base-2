"""Avaliação explícita de uma execução escolhida no conjunto de teste MNIST."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from exercicios.projeto_pratico_02.dados import carregar_teste
from exercicios.modelos.mlp import MLP


def avaliar(pasta_execucao):
    pasta_execucao = pasta_execucao.resolve()
    with (pasta_execucao / "metricas_treinamento.json").open(encoding="utf-8") as arquivo:
        treinamento = json.load(arquivo)
    configuracao = treinamento["configuracao"]
    modelo = MLP(
        ocultos=configuracao["unidades_ocultas"],
        taxa_aprendizado=configuracao["taxa_aprendizado"],
        seed=configuracao["semente"],
    )
    modelo.carregar_pesos(pasta_execucao / "pesos.npz")

    X_teste, y_teste = carregar_teste()
    inicio = perf_counter()
    previsoes = modelo.prever(X_teste)
    duracao = perf_counter() - inicio
    metricas = modelo.metricas(X_teste, y_teste)
    resultado = {
        "amostras_teste": len(X_teste),
        "loss": metricas["loss"],
        "acuracia": metricas["acuracia"],
        "quantidade_parametros": modelo.quantidade_parametros(),
        "tempo_inferencia_total_segundos": duracao,
        "tempo_inferencia_por_digito_milissegundos": duracao * 1000 / len(X_teste),
        "epoca_avaliada": treinamento["melhor_epoca"],
    }
    marca_tempo = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    caminho = pasta_execucao / f"avaliacao_teste_{marca_tempo}.json"
    sufixo = 1
    while caminho.exists():
        caminho = pasta_execucao / f"avaliacao_teste_{marca_tempo}_{sufixo}.json"
        sufixo += 1
    caminho.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Loss no teste: {metricas['loss']:.4f}")
    print(f"Acurácia no teste: {metricas['acuracia']:.2%} (predições: {len(previsoes)})")
    print(f"Inferência por dígito: {resultado['tempo_inferencia_por_digito_milissegundos']:.6f} ms")
    print(f"Avaliação salva em: {caminho}")


def main():
    parser = argparse.ArgumentParser(description="Avalia uma execução selecionada nos 10 mil exemplos de teste.")
    parser.add_argument("pasta_execucao", type=Path, help="pasta da execução criada pelo treinamento")
    args = parser.parse_args()
    avaliar(args.pasta_execucao)


if __name__ == "__main__":
    main()
