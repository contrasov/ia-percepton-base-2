"""Augmentation moderada para minibatches de imagens MNIST em CPU."""

import math

import torch
from torch.nn import functional as F


def _mascara_lote(imagens, probabilidade, gerador):
    if not 0 <= probabilidade <= 1:
        raise ValueError("a probabilidade deve estar entre 0 e 1")
    return torch.rand((len(imagens), 1, 1, 1), generator=gerador) < probabilidade


def _selecionar_transformados(originais, transformados, mascara):
    return torch.where(mascara, transformados, originais)


def _transformacao_afim(imagens, configuracao, gerador):
    lote, _, altura, largura = imagens.shape
    device = imagens.device
    dtype = imagens.dtype

    angulo = (torch.rand(lote, generator=gerador) * 2 - 1) * math.radians(configuracao["rotacao_max_graus"])
    cisalhamento = (torch.rand(lote, generator=gerador) * 2 - 1) * math.radians(configuracao["cisalhamento_max_graus"])
    escala = configuracao["escala_min"] + torch.rand(lote, generator=gerador) * (
        configuracao["escala_max"] - configuracao["escala_min"]
    )
    fracao = configuracao["translacao_max_fracao"]
    tx = (torch.rand(lote, generator=gerador) * 2 - 1) * (2 * fracao)
    ty = (torch.rand(lote, generator=gerador) * 2 - 1) * (2 * fracao)

    cos = torch.cos(angulo)
    sin = torch.sin(angulo)
    shear = torch.tan(cisalhamento)
    theta = torch.zeros((lote, 2, 3), dtype=dtype)
    theta[:, 0, 0] = escala * cos
    theta[:, 0, 1] = escala * (cos * shear - sin)
    theta[:, 1, 0] = escala * sin
    theta[:, 1, 1] = escala * (sin * shear + cos)
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    theta = theta.to(device)

    grade = F.affine_grid(theta, imagens.shape, align_corners=False)
    return F.grid_sample(imagens, grade, mode="bilinear", padding_mode="zeros", align_corners=False)


def _deformacao_elastica(imagens, configuracao, gerador):
    lote, _, altura, largura = imagens.shape
    ruido = torch.randn((lote, 2, altura, largura), generator=gerador, dtype=imagens.dtype)
    kernel = configuracao["kernel_suavizacao"]
    padding = kernel // 2
    campo = F.avg_pool2d(ruido, kernel, stride=1, padding=padding)
    campo = F.avg_pool2d(campo, kernel, stride=1, padding=padding)
    escala = campo.flatten(2).std(dim=2, keepdim=True).reshape(lote, 2, 1, 1).clamp_min(1e-6)
    campo = campo / escala
    campo *= 2 * configuracao["deslocamento_max_pixels"] / max(altura, largura)

    theta = torch.eye(2, 3, dtype=imagens.dtype).unsqueeze(0).expand(lote, -1, -1)
    grade = F.affine_grid(theta, imagens.shape, align_corners=False)
    grade = grade + campo.permute(0, 2, 3, 1).to(imagens.device)
    return F.grid_sample(imagens, grade, mode="bilinear", padding_mode="zeros", align_corners=False)


def _morfologia(imagens, kernel, dilatar):
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("o kernel de erosão/dilatação deve ser ímpar e positivo")
    padding = kernel // 2
    padded = F.pad(imagens, (padding, padding, padding, padding), mode="replicate")
    if dilatar:
        return F.max_pool2d(padded, kernel, stride=1)
    return -F.max_pool2d(-padded, kernel, stride=1)


def _desfoque_gaussiano(imagens, configuracao):
    sigma = configuracao["sigma"]
    kernel_size = configuracao["kernel_size"]
    if sigma <= 0 or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("o desfoque precisa de sigma positivo e kernel ímpar >= 3")
    raio = kernel_size // 2
    coordenadas = torch.arange(-raio, raio + 1, dtype=imagens.dtype, device=imagens.device)
    kernel_1d = torch.exp(-(coordenadas ** 2) / (2 * sigma ** 2))
    kernel_1d /= kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d).view(1, 1, kernel_size, kernel_size)
    padded = F.pad(imagens, (raio, raio, raio, raio), mode="reflect")
    return F.conv2d(padded, kernel_2d)


def aplicar_augmentation(imagens, configuracao, gerador):
    """Aplica transformações probabilísticas em imagens N x 1 x H x W na CPU."""
    if imagens.device.type != "cpu":
        raise ValueError("aplique augmentation antes de mover o minibatch para a GPU")

    transformacao = configuracao["afim"]
    mascara = _mascara_lote(imagens, transformacao["probabilidade"], gerador)
    if mascara.any():
        imagens = _selecionar_transformados(
            imagens, _transformacao_afim(imagens, transformacao, gerador), mascara
        )

    transformacao = configuracao["elastica"]
    mascara = _mascara_lote(imagens, transformacao["probabilidade"], gerador)
    if mascara.any():
        imagens = _selecionar_transformados(
            imagens, _deformacao_elastica(imagens, transformacao, gerador), mascara
        )

    for nome, dilatar in (("erosao", False), ("dilatacao", True)):
        transformacao = configuracao[nome]
        mascara = _mascara_lote(imagens, transformacao["probabilidade"], gerador)
        if mascara.any():
            transformadas = _morfologia(imagens, transformacao["kernel_size"], dilatar)
            imagens = _selecionar_transformados(imagens, transformadas, mascara)

    transformacao = configuracao["desfoque_gaussiano"]
    mascara = _mascara_lote(imagens, transformacao["probabilidade"], gerador)
    if mascara.any():
        imagens = _selecionar_transformados(
            imagens, _desfoque_gaussiano(imagens, transformacao), mascara
        )

    transformacao = configuracao["ruido_gaussiano"]
    mascara = _mascara_lote(imagens, transformacao["probabilidade"], gerador)
    if mascara.any():
        ruido = torch.randn(imagens.shape, generator=gerador, dtype=imagens.dtype)
        transformadas = (imagens + ruido * transformacao["desvio_padrao"]).clamp(0, 1)
        imagens = _selecionar_transformados(imagens, transformadas, mascara)
    return imagens
