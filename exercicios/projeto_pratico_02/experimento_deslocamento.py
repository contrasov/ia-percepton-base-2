"""Mede a robustez de MLP, LeNet-5 ou CNN a deslocamentos no MNIST."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from exercicios.modelos.cnn import CNN
from exercicios.modelos.lenet5 import LeNet5
from exercicios.modelos.mlp import MLP
from exercicios.projeto_pratico_02.dados import RAIZ_PROJETO, carregar_teste, carregar_treino_validacao
from exercicios.transformacoes_imagem import deslocar_imagens


# Escolha "mlp", "lenet5", "cnn_comparacao" ou "cnn_teste".
TIPO_MODELO = "mlp"
PASTA_EXECUCAO = RAIZ_PROJETO / "resultados" / "pp02" / "execucao_20261128T223328Z"
PASTA_EXECUCAO_LENET5 = RAIZ_PROJETO / "resultados" / "pp02" / "lenet5" / "execucao_20261129T170954Z"
PASTA_CNN_SEM_AUGMENTACAO = RAIZ_PROJETO / "resultados" / "pp02" / "cnn" / "execucao_20261129T190902Z"
PASTA_CNN_COM_AUGMENTACAO = RAIZ_PROJETO / "resultados" / "pp02" / "cnn" / "execucao_20261129T194718Z"
ACURACIA_BASELINE_MLP = 0.9794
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


def calcular_acuracia(modelo, imagens, rotulos, tipo_modelo, dispositivo=None):
    if tipo_modelo == "mlp":
        previsoes = modelo.prever(imagens.reshape(len(imagens), -1))
        return float(np.mean(previsoes == rotulos))

    tensor = torch.from_numpy(imagens[:, np.newaxis, :, :])
    if tipo_modelo == "lenet5":
        tensor = F.pad(tensor, (2, 2, 2, 2), mode="constant", value=0)
    tensor = tensor.to(dispositivo)
    alvos = torch.from_numpy(rotulos.astype(np.int64, copy=False)).to(dispositivo)
    modelo.eval()
    with torch.no_grad():
        previsoes = modelo(tensor).argmax(dim=1)
    return float((previsoes == alvos).float().mean().item())


def carregar_modelo(pasta_execucao, tipo_modelo):
    with (pasta_execucao / "metricas_treinamento.json").open(encoding="utf-8") as arquivo:
        treinamento = json.load(arquivo)
    configuracao = treinamento["configuracao"]
    if tipo_modelo == "mlp":
        modelo = MLP(
            ocultos=configuracao["unidades_ocultas"],
            taxa_aprendizado=configuracao["taxa_aprendizado"],
            seed=configuracao["semente"],
        )
        modelo.carregar_pesos(pasta_execucao / "pesos.npz")
        return modelo, None

    if tipo_modelo == "lenet5":
        dispositivo = torch.device(configuracao["dispositivo"])
        modelo = LeNet5().to(dispositivo)
        pesos = torch.load(
            pasta_execucao / "melhores_pesos.pt",
            map_location=dispositivo,
            weights_only=True,
        )
        modelo.load_state_dict(pesos)
        modelo.eval()
        return modelo, dispositivo

    if tipo_modelo == "cnn":
        dispositivo = torch.device(configuracao["dispositivo"])
        modelo = CNN().to(dispositivo)
        pesos = torch.load(
            pasta_execucao / "melhores_pesos.pt",
            map_location=dispositivo,
            weights_only=True,
        )
        modelo.load_state_dict(pesos)
        modelo.eval()
        return modelo, dispositivo

    raise ValueError("tipo_modelo deve ser 'mlp', 'lenet5' ou 'cnn'")


def acuracia_avaliacao_salva(pasta_execucao):
    arquivos = sorted(pasta_execucao.glob("avaliacao_teste_*.json"))
    if not arquivos:
        return None
    with arquivos[-1].open(encoding="utf-8") as arquivo:
        return float(json.load(arquivo)["acuracia"])


def carregar_checkpoint_cnn(pasta_execucao, epoca_esperada, loss_esperado, augmentation_esperado):
    with (pasta_execucao / "metricas_treinamento.json").open(encoding="utf-8") as arquivo:
        treinamento = json.load(arquivo)
    configuracao = treinamento["configuracao"]
    loss_validacao = treinamento["metricas_melhor_epoca"]["validacao"]["loss"]
    augmentation = configuracao.get("augmentation", {}).get("ativo", False)
    if treinamento["melhor_epoca"] != epoca_esperada:
        raise ValueError(f"Época inesperada em {pasta_execucao}: {treinamento['melhor_epoca']}")
    if not np.isclose(loss_validacao, loss_esperado, atol=0.0002):
        raise ValueError(f"Loss de validação inesperado em {pasta_execucao}: {loss_validacao}")
    if augmentation != augmentation_esperado or configuracao["semente"] != 41:
        raise ValueError(f"Metadados não correspondem ao checkpoint selecionado: {pasta_execucao}")

    dispositivo = torch.device(configuracao["dispositivo"])
    modelo = CNN().to(dispositivo)
    pesos = torch.load(
        pasta_execucao / "melhores_pesos.pt",
        map_location=dispositivo,
        weights_only=True,
    )
    modelo.load_state_dict(pesos)
    modelo.eval()
    return modelo, dispositivo, treinamento


def calcular_acuracia_cnn(modelo, imagens, rotulos, dispositivo):
    tensor = torch.from_numpy(imagens[:, np.newaxis, :, :]).to(dispositivo)
    alvos = torch.from_numpy(rotulos.astype(np.int64, copy=False)).to(dispositivo)
    modelo.eval()
    with torch.no_grad():
        previsoes = modelo(tensor).argmax(dim=1)
    return float((previsoes == alvos).float().mean().item())


def criar_pasta_comparacao_cnn():
    raiz = RAIZ_PROJETO / "resultados" / "pp02" / "cnn" / "comparacoes_deslocamento_validacao"
    raiz.mkdir(parents=True, exist_ok=True)
    marca_tempo = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = raiz / f"comparacao_{marca_tempo}"
    pasta = base
    sufixo = 1
    while pasta.exists():
        pasta = raiz / f"{base.name}_{sufixo}"
        sufixo += 1
    pasta.mkdir()
    return pasta


def salvar_grafico_comparativo_cnn(resultados, caminho):
    deslocamentos = [item["deslocamento_pixels"] for item in resultados]
    fig, eixo = plt.subplots(figsize=(8, 5))
    for chave, rotulo, cor in (
        ("sem_augmentation", "Sem augmentation", "#2563eb"),
        ("com_augmentation", "Com augmentation", "#f59e0b"),
    ):
        medias = [item[chave]["acuracia_media"] * 100 for item in resultados]
        eixo.plot(deslocamentos, medias, marker="o", label=rotulo, color=cor)
    eixo.set(
        xlabel="Deslocamento (pixels)", ylabel="Acurácia média (%)",
        title="CNN: efeito do deslocamento na validação", xticks=deslocamentos,
    )
    eixo.set_ylim(0, 100)
    eixo.grid(alpha=0.3)
    eixo.legend()
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def salvar_tabela_comparativa_cnn(resultados, caminho):
    direcoes_colunas = ["cima", "baixo", "esquerda", "direita", "media"]
    campos = ["deslocamento_pixels"]
    for chave in ("sem_augmentation", "com_augmentation"):
        campos.extend(f"{chave}_{direcao}_percent" for direcao in direcoes_colunas)
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=campos)
        escritor.writeheader()
        for item in resultados:
            linha = {"deslocamento_pixels": item["deslocamento_pixels"]}
            for chave in ("sem_augmentation", "com_augmentation"):
                dados = item[chave]["acuracia_por_direcao"]
                for direcao in direcoes_colunas[:-1]:
                    linha[f"{chave}_{direcao}_percent"] = round(100 * dados[direcao], 2)
                linha[f"{chave}_media_percent"] = round(100 * item[chave]["acuracia_media"], 2)
            escritor.writerow(linha)


def executar_comparacao_cnn():
    modelos = {
        "sem_augmentation": carregar_checkpoint_cnn(
            PASTA_CNN_SEM_AUGMENTACAO.resolve(), 23, 0.0442, False
        ),
        "com_augmentation": carregar_checkpoint_cnn(
            PASTA_CNN_COM_AUGMENTACAO.resolve(), 18, 0.0480, True
        ),
    }
    sementes = {dados[2]["configuracao"]["semente"] for dados in modelos.values()}
    if len(sementes) != 1:
        raise ValueError("As duas CNNs precisam usar a mesma semente para a divisão de dados")
    semente = sementes.pop()
    _, _, X_validacao, y_validacao = carregar_treino_validacao(semente)
    imagens = X_validacao.reshape(-1, 28, 28)
    print(f"Conjunto usado: validação ({len(y_validacao)} imagens); teste não carregado.")

    resultados = []
    for pixels in range(7):
        registro = {"deslocamento_pixels": pixels}
        for chave, (modelo, dispositivo, treinamento) in modelos.items():
            por_direcao = {}
            for direcao in DIRECOES:
                deslocadas = imagens if pixels == 0 else deslocar_imagens(imagens, pixels, direcao)
                por_direcao[direcao] = calcular_acuracia_cnn(
                    modelo, deslocadas, y_validacao, dispositivo
                )
            media = float(np.mean(list(por_direcao.values())))
            registro[chave] = {
                "melhor_epoca": treinamento["melhor_epoca"],
                "loss_validacao_melhor_epoca": treinamento["metricas_melhor_epoca"]["validacao"]["loss"],
                "acuracia_por_direcao": por_direcao,
                "acuracia_media": media,
            }
        resultados.append(registro)
        print(
            f"{pixels} px — média sem augmentation: "
            f"{registro['sem_augmentation']['acuracia_media']:.2%}; "
            f"com augmentation: {registro['com_augmentation']['acuracia_media']:.2%}"
        )

    pasta_saida = criar_pasta_comparacao_cnn()
    metadados = {
        "conjunto": "validacao",
        "amostras": len(y_validacao),
        "semente_divisao": semente,
        "execucoes": {
            chave: {
                "pasta": str((PASTA_CNN_SEM_AUGMENTACAO if chave == "sem_augmentation" else PASTA_CNN_COM_AUGMENTACAO).resolve()),
                "melhor_epoca": modelo_info[2]["melhor_epoca"],
                "loss_validacao": modelo_info[2]["metricas_melhor_epoca"]["validacao"]["loss"],
                "augmentation_ativo": modelo_info[2]["configuracao"].get("augmentation", {}).get("ativo", False),
            }
            for chave, modelo_info in modelos.items()
        },
        "resultados": resultados,
    }
    (pasta_saida / "resultados_deslocamento_validacao.json").write_text(
        json.dumps(metadados, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    salvar_tabela_comparativa_cnn(resultados, pasta_saida / "tabela_acuracias.csv")
    salvar_grafico_comparativo_cnn(resultados, pasta_saida / "comparacao_acuracia_media.png")
    print(f"Tabela, gráfico e métricas salvos em: {pasta_saida}")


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
    if TIPO_MODELO == "cnn_comparacao":
        executar_comparacao_cnn()
        return

    if TIPO_MODELO == "cnn_teste":
        pasta_execucao = PASTA_CNN_COM_AUGMENTACAO.resolve()
        modelo, dispositivo, _ = carregar_checkpoint_cnn(pasta_execucao, 18, 0.0480, True)
        tipo_predicao = "cnn"
    elif TIPO_MODELO == "lenet5":
        pasta_execucao = PASTA_EXECUCAO_LENET5.resolve()
        modelo, dispositivo = carregar_modelo(pasta_execucao, TIPO_MODELO)
        tipo_predicao = TIPO_MODELO
    elif TIPO_MODELO == "mlp":
        pasta_execucao = PASTA_EXECUCAO.resolve()
        modelo, dispositivo = carregar_modelo(pasta_execucao, TIPO_MODELO)
        tipo_predicao = TIPO_MODELO
    else:
        raise ValueError("TIPO_MODELO deve ser 'mlp', 'lenet5', 'cnn_comparacao' ou 'cnn_teste'")

    X_teste, y_teste = carregar_teste()
    imagens = X_teste.reshape(-1, 28, 28)

    baseline = calcular_acuracia(modelo, imagens, y_teste, tipo_predicao, dispositivo)
    acuracia_salva = acuracia_avaliacao_salva(pasta_execucao)
    acuracia_esperada = ACURACIA_BASELINE_MLP if TIPO_MODELO == "mlp" else acuracia_salva
    confere_esperado = (
        None if acuracia_esperada is None
        else bool(np.isclose(baseline, acuracia_esperada, atol=1e-12))
    )
    confere_salvo = (
        None if acuracia_salva is None
        else bool(np.isclose(baseline, acuracia_salva, atol=1e-12))
    )
    print(f"Modelo: {tipo_predicao}")
    print(f"Baseline calculado: {baseline:.2%}")
    if acuracia_esperada is not None:
        print(f"Baseline esperado: {acuracia_esperada:.2%} — confere: {'sim' if confere_esperado else 'não'}")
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
            por_direcao[direcao] = calcular_acuracia(
                modelo, deslocadas, y_teste, tipo_predicao, dispositivo
            )
            print(f"{pixels} px {direcao}: {por_direcao[direcao]:.2%}")
        resultados.append({
            "deslocamento_pixels": pixels,
            "acuracia_por_direcao": por_direcao,
            "acuracia_media": float(np.mean(list(por_direcao.values()))),
        })

    pasta_saida = criar_pasta_experimento(pasta_execucao)
    dados = {
        "modelo": tipo_predicao,
        "execucao_modelo": str(pasta_execucao),
        "amostras_teste": len(y_teste),
        "acuracia_baseline_esperada": acuracia_esperada,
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
