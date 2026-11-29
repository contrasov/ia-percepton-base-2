"""Treinamento da CNN própria do PP02 usando PyTorch."""

from datetime import datetime, timezone
import json
from pathlib import Path
import random
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from exercicios.modelos.cnn import CNN
from exercicios.projeto_pratico_02.augmentacao import aplicar_augmentation
from exercicios.projeto_pratico_02.dados import RAIZ_PROJETO, carregar_treino_validacao


# Hiperparâmetros editáveis antes do treinamento.
TAXA_APRENDIZADO = 0.10
TAMANHO_LOTE = 50
EPOCAS_MAXIMAS = 30
PACIENCIA = 5
SEMENTE = 41
DISPOSITIVO = "auto"  # "auto", "cpu" ou "cuda"
PASTA_RESULTADOS = RAIZ_PROJETO / "resultados" / "pp02" / "cnn"
PARAMETROS_ESPERADOS = 9_950
AUGMENTACAO_ATIVA = True
CONFIGURACAO_AUGMENTACAO = {
    "afim": {
        "probabilidade": 0.70,
        "rotacao_max_graus": 10.0,
        "translacao_max_fracao": 0.08,
        "escala_min": 0.95,
        "escala_max": 1.05,
        "cisalhamento_max_graus": 5.0,
    },
    "elastica": {
        "probabilidade": 0.10,
        "deslocamento_max_pixels": 1.0,
        "kernel_suavizacao": 7,
    },
    "erosao": {"probabilidade": 0.05, "kernel_size": 3},
    "dilatacao": {"probabilidade": 0.05, "kernel_size": 3},
    "desfoque_gaussiano": {"probabilidade": 0.10, "sigma": 0.6, "kernel_size": 5},
    "ruido_gaussiano": {"probabilidade": 0.10, "desvio_padrao": 0.04},
}


def escolher_dispositivo():
    if DISPOSITIVO == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if DISPOSITIVO == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DISPOSITIVO está como 'cuda', mas CUDA não está disponível")
    if DISPOSITIVO not in {"cpu", "cuda"}:
        raise ValueError("DISPOSITIVO deve ser 'auto', 'cpu' ou 'cuda'")
    return torch.device(DISPOSITIVO)


def configurar_sementes(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semente)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def criar_loader(X, y, embaralhar, tamanho_lote, semente):
    imagens = torch.from_numpy(X.reshape(-1, 1, 28, 28))
    rotulos = torch.from_numpy(y.astype(np.int64, copy=False))
    gerador = torch.Generator()
    gerador.manual_seed(semente)
    return DataLoader(
        TensorDataset(imagens, rotulos),
        batch_size=tamanho_lote,
        shuffle=embaralhar,
        generator=gerador,
        num_workers=0,
    )


def verificar_arquitetura(modelo, dispositivo):
    """Confere as formas intermediárias e os parâmetros treináveis."""
    x = torch.zeros(1, 1, 28, 28, device=dispositivo)
    formas = [tuple(x.shape)]
    with torch.no_grad():
        x = torch.relu(modelo.conv1(x)); formas.append(tuple(x.shape))
        x = modelo.pool1(x); formas.append(tuple(x.shape))
        x = torch.relu(modelo.conv2(x)); formas.append(tuple(x.shape))
        x = modelo.pool2(x); formas.append(tuple(x.shape))
        x = torch.relu(modelo.conv3(x)); formas.append(tuple(x.shape))
        x = modelo.global_pool(x); formas.append(tuple(x.shape))
        x = torch.flatten(x, start_dim=1); formas.append(tuple(x.shape))
        x = modelo.output(x); formas.append(tuple(x.shape))
    esperadas = [
        (1, 1, 28, 28),
        (1, 12, 28, 28), (1, 12, 14, 14),
        (1, 20, 14, 14), (1, 20, 7, 7), (1, 40, 7, 7),
        (1, 40, 1, 1), (1, 40), (1, 10),
    ]
    if formas != esperadas:
        raise RuntimeError(f"Dimensões inesperadas da CNN: {formas}")
    parametros = modelo.quantidade_parametros()
    if parametros != PARAMETROS_ESPERADOS:
        raise RuntimeError(f"Esperados {PARAMETROS_ESPERADOS} parâmetros, encontrados {parametros}")
    print(f"Dimensões verificadas: {formas}")
    print(f"Parâmetros treináveis: {parametros:,}")


def calcular_metricas(modelo, loader, funcao_perda, dispositivo):
    modelo.eval()
    perda_total = 0.0
    acertos = 0
    total = 0
    with torch.no_grad():
        for imagens, rotulos in loader:
            imagens = imagens.to(dispositivo)
            rotulos = rotulos.to(dispositivo)
            logits = modelo(imagens)
            perda_total += funcao_perda(logits, rotulos).item() * rotulos.size(0)
            acertos += (logits.argmax(dim=1) == rotulos).sum().item()
            total += rotulos.size(0)
    return {"loss": perda_total / total, "acuracia": acertos / total}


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
    eixos[0].set(xlabel="Época", ylabel="Cross entropy", title="Loss")
    eixos[1].plot(epocas, [item["treino"]["acuracia"] for item in historico], label="Treino")
    eixos[1].plot(epocas, [item["validacao"]["acuracia"] for item in historico], label="Validação")
    eixos[1].set(xlabel="Época", ylabel="Acurácia", title="Acurácia", ylim=(0, 1))
    for eixo in eixos:
        eixo.grid(alpha=0.3)
        eixo.legend()
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def salvar_comparacao_augmentation(X, y, caminho):
    quantidade = min(8, len(X))
    indices = np.random.default_rng(SEMENTE).choice(len(X), size=quantidade, replace=False)
    originais = torch.from_numpy(X[indices].reshape(-1, 1, 28, 28).copy())
    gerador = torch.Generator().manual_seed(SEMENTE + 1)
    transformadas = aplicar_augmentation(originais, CONFIGURACAO_AUGMENTACAO, gerador)

    fig, eixos = plt.subplots(2, quantidade, figsize=(1.8 * quantidade, 4))
    if quantidade == 1:
        eixos = np.asarray(eixos).reshape(2, 1)
    for indice in range(quantidade):
        eixos[0, indice].imshow(originais[indice, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        eixos[1, indice].imshow(transformadas[indice, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        eixos[0, indice].set_title(f"Rótulo {int(y[indices[indice]])}")
        eixos[0, indice].axis("off")
        eixos[1, indice].axis("off")
    eixos[0, 0].set_ylabel("Original")
    eixos[1, 0].set_ylabel("Transformada")
    status = "ativo" if AUGMENTACAO_ATIVA else "desativado (prévia)"
    fig.suptitle(f"Augmentation de treino: {status}")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)


def executar(limite_amostras=None, epocas_maximas=None, pasta_resultados=None):
    configurar_sementes(SEMENTE)
    dispositivo = escolher_dispositivo()
    X_treino, y_treino, X_validacao, y_validacao = carregar_treino_validacao(SEMENTE)
    amostras_treino_total = len(X_treino)
    amostras_validacao_total = len(X_validacao)
    if limite_amostras is not None:
        X_treino, y_treino = X_treino[:limite_amostras], y_treino[:limite_amostras]
        X_validacao, y_validacao = X_validacao[:limite_amostras], y_validacao[:limite_amostras]

    loader_treino = criar_loader(X_treino, y_treino, True, TAMANHO_LOTE, SEMENTE)
    loader_treino_metricas = criar_loader(X_treino, y_treino, False, TAMANHO_LOTE, SEMENTE)
    loader_validacao = criar_loader(X_validacao, y_validacao, False, TAMANHO_LOTE, SEMENTE)
    gerador_augmentation = torch.Generator().manual_seed(SEMENTE + 1)

    modelo = CNN().to(dispositivo)
    verificar_arquitetura(modelo, dispositivo)
    funcao_perda = nn.CrossEntropyLoss()
    otimizador = torch.optim.SGD(modelo.parameters(), lr=TAXA_APRENDIZADO)
    max_epocas = EPOCAS_MAXIMAS if epocas_maximas is None else epocas_maximas
    historico = []
    melhor_loss = float("inf")
    melhor_epoca = 0
    melhores_pesos = None
    epocas_sem_melhora = 0

    inicio_treinamento = perf_counter()
    for epoca in range(1, max_epocas + 1):
        modelo.train()
        for imagens, rotulos in loader_treino:
            if AUGMENTACAO_ATIVA:
                imagens = aplicar_augmentation(imagens, CONFIGURACAO_AUGMENTACAO, gerador_augmentation)
            imagens = imagens.to(dispositivo)
            rotulos = rotulos.to(dispositivo)
            otimizador.zero_grad(set_to_none=True)
            logits = modelo(imagens)
            perda = funcao_perda(logits, rotulos)
            perda.backward()
            otimizador.step()

        metricas_treino = calcular_metricas(modelo, loader_treino_metricas, funcao_perda, dispositivo)
        metricas_validacao = calcular_metricas(modelo, loader_validacao, funcao_perda, dispositivo)
        historico.append({
            "epoca": epoca,
            "treino": metricas_treino,
            "validacao": metricas_validacao,
        })
        print(
            f"Época {epoca}/{max_epocas} — "
            f"loss treino: {metricas_treino['loss']:.4f}, "
            f"validação: {metricas_validacao['loss']:.4f} — "
            f"acurácia treino: {metricas_treino['acuracia']:.2%}, "
            f"validação: {metricas_validacao['acuracia']:.2%}"
        )

        if metricas_validacao["loss"] < melhor_loss:
            melhor_loss = metricas_validacao["loss"]
            melhor_epoca = epoca
            melhores_pesos = {
                nome: tensor.detach().cpu().clone()
                for nome, tensor in modelo.state_dict().items()
            }
            epocas_sem_melhora = 0
        else:
            epocas_sem_melhora += 1
            if epocas_sem_melhora >= PACIENCIA:
                print(f"Early stopping: sem melhora na validação por {PACIENCIA} épocas.")
                break

    duracao = perf_counter() - inicio_treinamento
    modelo.load_state_dict(melhores_pesos)
    diretorio_resultados = PASTA_RESULTADOS if pasta_resultados is None else Path(pasta_resultados)
    pasta = criar_pasta_execucao(diretorio_resultados)
    torch.save(modelo.state_dict(), pasta / "melhores_pesos.pt")

    configuracao = {
        "taxa_aprendizado": TAXA_APRENDIZADO,
        "otimizador": "SGD sem momentum",
        "tamanho_lote": TAMANHO_LOTE,
        "epocas_maximas": max_epocas,
        "paciencia": PACIENCIA,
        "semente": SEMENTE,
        "dispositivo": str(dispositivo),
        "amostras_treino": len(X_treino),
        "amostras_validacao": len(X_validacao),
        "divisao_original_treino": amostras_treino_total,
        "divisao_original_validacao": amostras_validacao_total,
        "augmentation": {
            "ativo": AUGMENTACAO_ATIVA,
            "configuracao": CONFIGURACAO_AUGMENTACAO,
        },
    }
    metricas = {
        "configuracao": configuracao,
        "quantidade_parametros": modelo.quantidade_parametros(),
        "melhor_epoca": melhor_epoca,
        "epocas_executadas": len(historico),
        "duracao_treinamento_segundos": duracao,
        "metricas_melhor_epoca": historico[melhor_epoca - 1],
        "historico": historico,
    }
    (pasta / "metricas_treinamento.json").write_text(
        json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    salvar_graficos(historico, pasta / "curvas.png")
    salvar_comparacao_augmentation(X_treino, y_treino, pasta / "augmentation_exemplos.png")
    print(f"Dispositivo: {dispositivo}")
    print(f"Duração do treinamento: {duracao:.2f} s")
    print(f"Execução salva em: {pasta}")
    return pasta


def main():
    executar()


if __name__ == "__main__":
    main()
