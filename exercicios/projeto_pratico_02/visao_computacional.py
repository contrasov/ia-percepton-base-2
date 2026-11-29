"""Segmentação didática de dígitos em quadros, webcam e imagens estáticas.

O módulo não classifica os recortes. Todo componente filtrado é preservado na
lista de rejeitados com seu motivo para permitir auditoria posterior.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter

# O wheel OpenCV inclui Qt/XCB, mas nem sempre o plugin Qt Wayland. Em sessões
# Wayland com XWayland disponível, selecionar XCB evita abrir uma janela preta.
if os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
    plataforma_qt = os.environ.get("QT_QPA_PLATFORM", "")
    if not plataforma_qt or plataforma_qt.startswith("wayland"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np


# Fonte: índice inteiro para webcam, caminho de imagem ou caminho de vídeo.
FONTE = 0
DEPURACAO = True
METODO_LIMIAR = "otsu"  # "otsu" ou "adaptativo"
POLARIDADE = "escuro"  # "escuro", "claro" ou "auto"
TAMANHO_BLUR = 5
TAMANHO_KERNEL_MORFOLOGIA = 3
OPERACOES_MORFOLOGICAS = ("fechamento", "abertura")
AREA_MINIMA = 5
AREA_MAXIMA_FRACAO = 0.80
PROPORCAO_MINIMA = 0.08
PROPORCAO_MAXIMA = 2.20
ALTURA_MINIMA = 3
FOLGA_FRAGMENTOS = 6
SOBREPOSICAO_FRAGMENTOS = 0.45
LIMIAR_VALE_PROJECAO = 0.08
ROI_INTERATIVA = True
ROI_FIXA = None  # (x, y, largura, altura); usada se a seleção for cancelada.


@dataclass(frozen=True)
class Configuracao:
    metodo_limiar: str = METODO_LIMIAR
    polaridade: str = POLARIDADE
    tamanho_blur: int = TAMANHO_BLUR
    tamanho_kernel_morfologia: int = TAMANHO_KERNEL_MORFOLOGIA
    operacoes_morfologicas: tuple = OPERACOES_MORFOLOGICAS
    area_minima: int = AREA_MINIMA
    area_maxima_fracao: float = AREA_MAXIMA_FRACAO
    proporcao_minima: float = PROPORCAO_MINIMA
    proporcao_maxima: float = PROPORCAO_MAXIMA
    altura_minima: int = ALTURA_MINIMA
    folga_fragmentos: int = FOLGA_FRAGMENTOS
    sobreposicao_fragmentos: float = SOBREPOSICAO_FRAGMENTOS
    limiar_vale_projecao: float = LIMIAR_VALE_PROJECAO


CONFIGURACAO = Configuracao()


def _limiarizar(cinza, config):
    if config.metodo_limiar == "otsu":
        tipo = cv2.THRESH_BINARY + cv2.THRESH_OTSU
        _, binaria = cv2.threshold(cinza, 0, 255, tipo)
    elif config.metodo_limiar == "adaptativo":
        lado = max(3, config.tamanho_blur * 3)
        if lado % 2 == 0:
            lado += 1
        binaria = cv2.adaptiveThreshold(
            cinza, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, lado, 7,
        )
    else:
        raise ValueError("metodo_limiar deve ser 'otsu' ou 'adaptativo'")

    if config.polaridade == "escuro":
        binaria = cv2.bitwise_not(binaria)
    elif config.polaridade == "auto":
        # Em quadro com escrita escura, a tinta ocupa normalmente menos área.
        if np.count_nonzero(binaria) > binaria.size // 2:
            binaria = cv2.bitwise_not(binaria)
    elif config.polaridade != "claro":
        raise ValueError("polaridade deve ser 'escuro', 'claro' ou 'auto'")
    return binaria


def _unir_fragmentos(componentes, config):
    """Agrupa partes com grande sobreposição horizontal e pequena folga vertical."""
    pais = list(range(len(componentes)))

    def raiz(i):
        while pais[i] != i:
            pais[i] = pais[pais[i]]
            i = pais[i]
        return i

    for i, a in enumerate(componentes):
        ax, ay, aw, ah = a["bbox"]
        for j in range(i + 1, len(componentes)):
            bx, by, bw, bh = componentes[j]["bbox"]
            sobreposicao = max(0, min(ax + aw, bx + bw) - max(ax, bx))
            proporcao = sobreposicao / max(1, min(aw, bw))
            folga = max(by - (ay + ah), ay - (by + bh), 0)
            if proporcao >= config.sobreposicao_fragmentos and folga <= config.folga_fragmentos:
                ri, rj = raiz(i), raiz(j)
                pais[rj] = ri

    grupos = {}
    for i, componente in enumerate(componentes):
        grupos.setdefault(raiz(i), []).append(componente)
    saida = []
    for grupo in grupos.values():
        x0 = min(c["bbox"][0] for c in grupo)
        y0 = min(c["bbox"][1] for c in grupo)
        x1 = max(c["bbox"][0] + c["bbox"][2] for c in grupo)
        y1 = max(c["bbox"][1] + c["bbox"][3] for c in grupo)
        mascara = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        ids = []
        for c in grupo:
            x, y, w, h = c["bbox"]
            area = (slice(y - y0, y - y0 + h), slice(x - x0, x - x0 + w))
            mascara[area] = np.maximum(mascara[area], c["mascara"])
            ids.extend(c["ids"])
        saida.append({"bbox": (x0, y0, x1 - x0, y1 - y0), "mascara": mascara, "ids": ids})
    return saida


def _dividir_por_vales(componente, config):
    """Divide caixas largas em vales verticais baixos, quando todos os pedaços cabem."""
    mascara = componente["mascara"]
    h, w = mascara.shape
    projecao = np.count_nonzero(mascara, axis=0)
    limite = max(1, int(np.ceil(h * config.limiar_vale_projecao)))
    vales = np.flatnonzero(projecao <= limite)
    cortes = []
    for valor in vales:
        if valor <= 1 or valor >= w - 2:
            continue
        if not cortes or valor > cortes[-1][-1] + 1:
            cortes.append([int(valor)])
        else:
            cortes[-1].append(int(valor))
    candidatos = [int(np.mean(v)) for v in cortes]
    if not candidatos:
        return [componente]

    limites = [0] + candidatos + [w]
    partes = []
    x0, y0, _, _ = componente["bbox"]
    for esquerda, direita in zip(limites, limites[1:]):
        sub = mascara[:, esquerda:direita]
        ys, xs = np.nonzero(sub)
        if len(xs) < config.area_minima or not len(xs):
            return [componente]
        xa, xb = int(xs.min()), int(xs.max()) + 1
        ya, yb = int(ys.min()), int(ys.max()) + 1
        partes.append({
            "bbox": (x0 + esquerda + xa, y0 + ya, xb - xa, yb - ya),
            "mascara": sub[ya:yb, xa:xb].copy(),
            "ids": list(componente["ids"]),
        })
    return partes if len(partes) > 1 else [componente]


def _normalizar(mascara):
    ys, xs = np.nonzero(mascara)
    if not len(xs):
        return np.zeros((28, 28), dtype=np.float32)
    recorte = mascara[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = recorte.shape
    escala = 20.0 / max(h, w)
    nw, nh = max(1, round(w * escala)), max(1, round(h * escala))
    redimensionada = cv2.resize(recorte, (nw, nh), interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_NEAREST)
    tela = np.zeros((28, 28), dtype=np.float32)
    x = (28 - nw) // 2
    y = (28 - nh) // 2
    tela[y:y + nh, x:x + nw] = redimensionada.astype(np.float32) / 255.0
    massa = tela.sum()
    if massa:
        cy, cx = np.indices(tela.shape)
        dx = int(round(13.5 - float((cx * tela).sum() / massa)))
        dy = int(round(13.5 - float((cy * tela).sum() / massa)))
        matriz = np.float32([[1, 0, dx], [0, 1, dy]])
        tela = cv2.warpAffine(tela, matriz, (28, 28), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return np.clip(tela, 0, 1).astype(np.float32)


def processar_quadro(quadro, roi=None, configuracao=CONFIGURACAO):
    """Processa um quadro/imagem e retorna candidatos, rejeitados e tempos.

    `roi` é (x, y, largura, altura) nas coordenadas do quadro de entrada.
    Candidatos contêm `recorte`, `bbox`, `linha`, `ordem_leitura` e `id`.
    """
    if quadro is None or not isinstance(quadro, np.ndarray) or quadro.size == 0:
        raise ValueError("quadro deve ser uma imagem NumPy não vazia")
    if quadro.ndim == 2:
        original = cv2.cvtColor(quadro, cv2.COLOR_GRAY2BGR)
    elif quadro.ndim == 3 and quadro.shape[2] == 3:
        original = quadro.copy()
    else:
        raise ValueError("quadro deve ter formato HxW ou HxWx3")

    tempos = {}
    t = perf_counter()
    altura, largura = original.shape[:2]
    if roi is None:
        x_roi, y_roi, w_roi, h_roi = 0, 0, largura, altura
    else:
        x_roi, y_roi, w_roi, h_roi = map(int, roi)
        if w_roi <= 0 or h_roi <= 0 or x_roi < 0 or y_roi < 0 or x_roi + w_roi > largura or y_roi + h_roi > altura:
            raise ValueError("roi deve estar dentro dos limites do quadro")
    area = original[y_roi:y_roi + h_roi, x_roi:x_roi + w_roi]
    tempos["roi_segundos"] = perf_counter() - t

    t = perf_counter()
    cinza = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    if configuracao.tamanho_blur > 1:
        lado = configuracao.tamanho_blur | 1
        cinza = cv2.GaussianBlur(cinza, (lado, lado), 0)
    binaria = _limiarizar(cinza, configuracao)
    tempos["preprocessamento_segundos"] = perf_counter() - t

    t = perf_counter()
    k = max(1, configuracao.tamanho_kernel_morfologia)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    for operacao in configuracao.operacoes_morfologicas:
        if operacao == "abertura":
            binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
        elif operacao == "fechamento":
            binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
        elif operacao == "erosao":
            binaria = cv2.erode(binaria, kernel)
        elif operacao == "dilatacao":
            binaria = cv2.dilate(binaria, kernel)
        else:
            raise ValueError(f"operação morfológica desconhecida: {operacao}")
    tempos["morfologia_segundos"] = perf_counter() - t

    t = perf_counter()
    numero, rotulos, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    componentes, rejeitados = [], []
    area_maxima = int(binaria.size * configuracao.area_maxima_fracao)
    for indice in range(1, numero):
        x, y, w, h, area_componente = map(int, stats[indice])
        bbox = (x + x_roi, y + y_roi, w, h)
        motivo = None
        proporcao = w / max(h, 1)
        if area_componente < configuracao.area_minima:
            motivo = "area_menor_que_minima"
        elif area_componente > area_maxima:
            motivo = "area_maior_que_limite"
        elif h < configuracao.altura_minima:
            motivo = "altura_menor_que_minima"
        elif proporcao < configuracao.proporcao_minima:
            motivo = "proporcao_fora_dos_limites"
        mascara = np.where(rotulos[y:y + h, x:x + w] == indice, 255, 0).astype(np.uint8)
        item = {"id": indice, "bbox": bbox, "area": area_componente, "motivo": motivo}
        if motivo:
            rejeitados.append(item)
        else:
            componentes.append({"bbox": (x, y, w, h), "mascara": mascara, "ids": [indice]})
    tempos["componentes_segundos"] = perf_counter() - t

    t = perf_counter()
    grupos = _unir_fragmentos(componentes, configuracao)
    candidatos_brutos = []
    for grupo in grupos:
        partes = _dividir_por_vales(grupo, configuracao)
        x, y, w, h = grupo["bbox"]
        if len(partes) == 1 and w > h * configuracao.proporcao_maxima:
            rejeitados.append({"id": grupo["ids"], "bbox": (x + x_roi, y + y_roi, w, h), "area": int(np.count_nonzero(grupo["mascara"])), "motivo": "componente_unido_ou_largo_sem_divisao_confiavel"})
            continue
        candidatos_brutos.extend(partes)

    candidatos_brutos.sort(key=lambda c: (c["bbox"][1] + c["bbox"][3] / 2, c["bbox"][0]))
    linhas = []
    for c in candidatos_brutos:
        x, y, w, h = c["bbox"]
        centro_y = y + h / 2
        linha = next((i for i, l in enumerate(linhas) if abs(centro_y - l["centro"]) <= max(h, l["altura"]) * 0.55), None)
        if linha is None:
            linhas.append({"centro": centro_y, "altura": h, "itens": [c]})
        else:
            linhas[linha]["itens"].append(c)
            l = linhas[linha]
            l["centro"] = float(np.mean([v["bbox"][1] + v["bbox"][3] / 2 for v in l["itens"]]))
            l["altura"] = max(l["altura"], h)
    linhas.sort(key=lambda l: l["centro"])
    candidatos = []
    ordem = 0
    for numero_linha, linha in enumerate(linhas):
        for c in sorted(linha["itens"], key=lambda item: item["bbox"][0]):
            x, y, w, h = c["bbox"]
            candidatos.append({
                "id": ordem,
                "recorte": _normalizar(c["mascara"]),
                "bbox": (x + x_roi, y + y_roi, w, h),
                "linha": numero_linha,
                "ordem_leitura": ordem,
                "componentes_origem": c["ids"],
            })
            ordem += 1
    tempos["agrupamento_normalizacao_segundos"] = perf_counter() - t
    tempos["total_segundos"] = sum(tempos.values())

    depuracao = {
        "original": original,
        "roi": (x_roi, y_roi, w_roi, h_roi),
        "binarizada": binaria,
        "componentes": rotulos,
        "candidatos": candidatos,
        "rejeitados": rejeitados,
    }
    return {"candidatos": candidatos, "rejeitados": rejeitados, "tempos": tempos, "depuracao": depuracao}


def _mostrar_depura(resultados):
    debug = resultados["depuracao"]
    original = debug["original"].copy()
    x, y, w, h = debug["roi"]
    cv2.rectangle(original, (x, y), (x + w, y + h), (255, 0, 0), 2)
    componentes = original.copy()
    for candidato in resultados["candidatos"]:
        x, y, w, h = candidato["bbox"]
        cv2.rectangle(componentes, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.putText(componentes, str(candidato["ordem_leitura"]), (x, max(15, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
    for item in resultados["rejeitados"]:
        x, y, w, h = item["bbox"]
        cv2.rectangle(componentes, (x, y), (x + w, y + h), (0, 0, 255), 1)
    recortes = np.zeros((56, max(56, 56 * len(resultados["candidatos"])), 3), dtype=np.uint8)
    for i, item in enumerate(resultados["candidatos"]):
        imagem = (item["recorte"] * 255).astype(np.uint8)
        recortes[14:42, i * 56 + 14:i * 56 + 42] = cv2.cvtColor(imagem, cv2.COLOR_GRAY2BGR)
    cv2.imshow("Quadro e ROI", original)
    cv2.imshow("Binarizada", debug["binarizada"])
    cv2.imshow("Componentes (verde=candidato, vermelho=rejeitado)", componentes)
    cv2.imshow("Recortes normalizados na ordem de leitura", recortes)


def _selecionar_roi(quadro):
    selecionada = cv2.selectROI("Selecione a ROI e pressione ENTER", quadro, False, False)
    cv2.destroyWindow("Selecione a ROI e pressione ENTER")
    if selecionada[2] > 0 and selecionada[3] > 0:
        return tuple(map(int, selecionada))
    return ROI_FIXA


def executar(fonte=FONTE, depuracao=DEPURACAO, roi_interativa=ROI_INTERATIVA):
    """Abre imagem, webcam ou vídeo; a função processadora é a mesma em todos."""
    if isinstance(fonte, (str, Path)):
        caminho = str(fonte)
        imagem = cv2.imread(caminho)
        if imagem is not None:
            roi = ROI_FIXA
            if roi_interativa:
                roi = _selecionar_roi(imagem)
            resultado = processar_quadro(imagem, roi)
            if depuracao:
                _mostrar_depura(resultado)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            return resultado
        captura = cv2.VideoCapture(caminho)
    else:
        captura = cv2.VideoCapture(int(fonte))
    if not captura.isOpened():
        raise RuntimeError(f"não foi possível abrir a fonte: {fonte}")
    roi = ROI_FIXA
    selecionar_roi = roi_interativa and roi is None
    resultados = None
    try:
        while True:
            ok, quadro = captura.read()
            if not ok:
                break
            if selecionar_roi:
                roi = _selecionar_roi(quadro)
                selecionar_roi = False
            resultados = processar_quadro(quadro, roi)
            if depuracao:
                _mostrar_depura(resultados)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        captura.release()
        if depuracao:
            cv2.destroyAllWindows()
    return resultados


if __name__ == "__main__":
    executar()
