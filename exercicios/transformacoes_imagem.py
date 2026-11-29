"""Transformações simples de imagem reutilizáveis entre arquiteturas."""

import numpy as np


def deslocar_imagens(imagens, pixels, direcao):
    """Translada imagens 2D ou lotes (..., altura, largura), preenchendo com zero.

    Os pixels que saem da imagem são descartados. A função não faz wraparound
    nem tenta recentralizar o conteúdo.
    """
    imagens = np.asarray(imagens)
    if imagens.ndim < 2:
        raise ValueError("imagens deve ter pelo menos duas dimensões (altura, largura)")
    if not isinstance(pixels, (int, np.integer)) or pixels < 0:
        raise ValueError("pixels deve ser um inteiro não negativo")
    if direcao not in {"cima", "baixo", "esquerda", "direita"}:
        raise ValueError("direcao deve ser 'cima', 'baixo', 'esquerda' ou 'direita'")

    altura, largura = imagens.shape[-2:]
    if pixels > min(altura, largura):
        raise ValueError("o deslocamento não pode exceder as dimensões da imagem")
    if pixels == 0:
        return imagens.copy()

    saida = np.zeros_like(imagens)
    if direcao == "cima":
        saida[..., :altura - pixels, :] = imagens[..., pixels:, :]
    elif direcao == "baixo":
        saida[..., pixels:, :] = imagens[..., :altura - pixels, :]
    elif direcao == "esquerda":
        saida[..., :, :largura - pixels] = imagens[..., :, pixels:]
    else:  # direita
        saida[..., :, pixels:] = imagens[..., :, :largura - pixels]
    return saida
