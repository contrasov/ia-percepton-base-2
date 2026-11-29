"""Segmentação e reconhecimento didático de dígitos em imagens e vídeo."""

from dataclasses import dataclass, replace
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
import torch
from torch.nn import functional as F

from exercicios.modelos.cnn import CNN
from exercicios.modelos.lenet5 import LeNet5
from exercicios.modelos.mlp import MLP


# Fonte: índice inteiro para webcam, caminho de imagem ou caminho de vídeo.
FONTE = 0
DEPURACAO = True
METODO_LIMIAR = "otsu"  # "otsu" ou "adaptativo"; tecla t alterna durante a captura
POLARIDADE = "escuro"  # "escuro", "claro" ou "auto"
CORRIGIR_ILUMINACAO = False  # mantido como opção experimental, desativado no pipeline básico
TAMANHO_BLUR = 5
TAMANHO_KERNEL_MORFOLOGIA = 3
OPERACOES_MORFOLOGICAS = ("fechamento",)
AREA_MINIMA = 30
AREA_MINIMA_FRACAO = 0.00005
AREA_MAXIMA_FRACAO = 0.05
AREA_CAIXA_MAXIMA_FRACAO = 0.12
AREA_CAIXA_PRE_MAXIMA_FRACAO = 0.45
LARGURA_MINIMA = 3
LARGURA_MAXIMA_FRACAO = 0.25
LARGURA_PRE_MAXIMA_FRACAO = 0.70
ALTURA_MAXIMA_FRACAO = 0.35
ALTURA_PRE_MAXIMA_FRACAO = 0.60
PROPORCAO_MINIMA = 0.10
PROPORCAO_MAXIMA = 2.20
ALTURA_MINIMA = 8
FOLGA_FRAGMENTOS = 0.18  # fração da altura típica dos dígitos
SOBREPOSICAO_FRAGMENTOS = 0.60
LIMIAR_VALE_PROJECAO = 0.04
LIMIAR_ADAPTATIVO = 5
UNIR_FRAGMENTOS_ATIVO = True
DIVIDIR_COMPONENTES_ATIVO = False
LIMIAR_ACEITACAO = 0.95  # aceita se a maior probabilidade for >= limiar
ROI_INTERATIVA = True
ROI_FIXA = None  # (x, y, largura, altura); usada se a seleção for cancelada.
MODELO = "cnn"  # "mlp", "lenet5" ou "cnn"
DISPOSITIVO = "auto"  # "auto", "cpu" ou "cuda"
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
CHECKPOINTS = {
    "mlp": RAIZ_PROJETO / "resultados/pp02/execucao_20261128T223328Z/pesos.npz",
    "lenet5": RAIZ_PROJETO / "resultados/pp02/lenet5/execucao_20261129T170954Z/melhores_pesos.pt",
    "cnn": RAIZ_PROJETO / "resultados/pp02/cnn/execucao_20261129T194718Z/melhores_pesos.pt",
}


@dataclass(frozen=True)
class Configuracao:
    metodo_limiar: str = METODO_LIMIAR
    polaridade: str = POLARIDADE
    corrigir_iluminacao: bool = CORRIGIR_ILUMINACAO
    tamanho_blur: int = TAMANHO_BLUR
    tamanho_kernel_morfologia: int = TAMANHO_KERNEL_MORFOLOGIA
    operacoes_morfologicas: tuple = OPERACOES_MORFOLOGICAS
    area_minima: int = AREA_MINIMA
    area_minima_fracao: float = AREA_MINIMA_FRACAO
    area_maxima_fracao: float = AREA_MAXIMA_FRACAO
    area_caixa_maxima_fracao: float = AREA_CAIXA_MAXIMA_FRACAO
    area_caixa_pre_maxima_fracao: float = AREA_CAIXA_PRE_MAXIMA_FRACAO
    largura_minima: int = LARGURA_MINIMA
    largura_maxima_fracao: float = LARGURA_MAXIMA_FRACAO
    largura_pre_maxima_fracao: float = LARGURA_PRE_MAXIMA_FRACAO
    altura_maxima_fracao: float = ALTURA_MAXIMA_FRACAO
    altura_pre_maxima_fracao: float = ALTURA_PRE_MAXIMA_FRACAO
    proporcao_minima: float = PROPORCAO_MINIMA
    proporcao_maxima: float = PROPORCAO_MAXIMA
    altura_minima: int = ALTURA_MINIMA
    folga_fragmentos: int = FOLGA_FRAGMENTOS
    sobreposicao_fragmentos: float = SOBREPOSICAO_FRAGMENTOS
    limiar_vale_projecao: float = LIMIAR_VALE_PROJECAO
    limiar_adaptativo: int = LIMIAR_ADAPTATIVO
    unir_fragmentos: bool = UNIR_FRAGMENTOS_ATIVO
    dividir_componentes: bool = DIVIDIR_COMPONENTES_ATIVO
    limiar_aceitacao: float = LIMIAR_ACEITACAO


CONFIGURACAO = Configuracao()


class Classificador:
    """Carrega um checkpoint explícito e classifica lotes de recortes MNIST."""

    def __init__(self, modelo=MODELO, checkpoints=CHECKPOINTS, dispositivo=DISPOSITIVO):
        if modelo not in checkpoints:
            raise ValueError("MODELO deve ser 'mlp', 'lenet5' ou 'cnn'")
        self.nome = modelo
        self.caminho = Path(checkpoints[modelo])
        if not self.caminho.is_file():
            raise FileNotFoundError(f"checkpoint de {modelo} não encontrado: {self.caminho}")

        if dispositivo == "auto":
            dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        if dispositivo not in {"cpu", "cuda"}:
            raise ValueError("DISPOSITIVO deve ser 'auto', 'cpu' ou 'cuda'")
        if dispositivo == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DISPOSITIVO está como 'cuda', mas CUDA não está disponível")
        self.dispositivo = torch.device(dispositivo)

        if modelo == "mlp":
            self.modelo = MLP()
            self.modelo.carregar_pesos(self.caminho)
        else:
            self.modelo = CNN() if modelo == "cnn" else LeNet5()
            pesos = torch.load(self.caminho, map_location=self.dispositivo, weights_only=True)
            self.modelo.load_state_dict(pesos)
            self.modelo.to(self.dispositivo)
            self.modelo.eval()

    def classificar(self, recortes):
        """Retorna (dígito, confiança) por recorte, preservando a ordem do lote."""
        if not recortes:
            return [], 0.0
        lote = np.stack(recortes).astype(np.float32, copy=False)
        inicio = perf_counter()
        if self.nome == "mlp":
            probabilidades = self.modelo.probabilidades(lote.reshape(len(lote), -1))
        else:
            imagens = torch.from_numpy(lote[:, None, :, :]).to(self.dispositivo)
            if self.nome == "lenet5":
                imagens = F.pad(imagens, (2, 2, 2, 2), mode="constant", value=0)
            if self.dispositivo.type == "cuda":
                torch.cuda.synchronize(self.dispositivo)
            with torch.inference_mode():
                logits = self.modelo(imagens)
                probabilidades = torch.softmax(logits, dim=1)
            if self.dispositivo.type == "cuda":
                torch.cuda.synchronize(self.dispositivo)
            probabilidades = probabilidades.cpu().numpy()
        duracao = perf_counter() - inicio
        classes = probabilidades.argmax(axis=1)
        confiancas = probabilidades[np.arange(len(classes)), classes]
        return [(int(classe), float(conf)) for classe, conf in zip(classes, confiancas)], duracao


def avaliar_limiares_chow(classificador, recortes_validos, rotulos_validos, recortes_intrusos, limiares, funcao_pontuacao=None):
    """Mede cobertura e rejeições em dígitos rotulados e exemplos intrusos.

    `funcao_pontuacao`, quando fornecida, recebe o dicionário de métricas de cada
    limiar e deve aplicar a fórmula de pontuação definida pelo trabalho.
    """
    validos = list(recortes_validos)
    intrusos = list(recortes_intrusos)
    rotulos = np.asarray(rotulos_validos, dtype=np.int64)
    if len(validos) != len(rotulos) or not validos or not intrusos:
        raise ValueError("informe recortes válidos rotulados e ao menos um recorte intruso")
    limiares = [float(limiar) for limiar in limiares]
    if any(not 0 <= limiar <= 1 for limiar in limiares):
        raise ValueError("todos os limiares devem estar entre 0 e 1")

    previsoes, _ = classificador.classificar(validos + intrusos)
    classes = np.array([classe for classe, _ in previsoes], dtype=np.int64)
    confiancas = np.array([confianca for _, confianca in previsoes], dtype=np.float64)
    classes_validas, classes_intrusas = classes[:len(validos)], classes[len(validos):]
    confiancas_validas, confiancas_intrusas = confiancas[:len(validos)], confiancas[len(validos):]
    resultados = []
    for limiar in limiares:
        aceitos_validos = confiancas_validas >= limiar
        intrusos_aceitos = confiancas_intrusas >= limiar
        certos_aceitos = aceitos_validos & (classes_validas == rotulos)
        incorretos_aceitos = aceitos_validos & (classes_validas != rotulos)
        metricas = {
            "limiar": limiar,
            "validos_total": len(validos),
            "validos_aceitos": int(aceitos_validos.sum()),
            "validos_rejeitados": int((~aceitos_validos).sum()),
            "validos_corretos_aceitos": int(certos_aceitos.sum()),
            "validos_incorretos_aceitos": int(incorretos_aceitos.sum()),
            "intrusos_total": len(intrusos),
            "intrusos_aceitos": int(intrusos_aceitos.sum()),
            "intrusos_rejeitados": int((~intrusos_aceitos).sum()),
            "cobertura_validos": float(aceitos_validos.mean()),
            "acuracia_validos_aceitos": float(certos_aceitos.sum() / max(1, aceitos_validos.sum())),
            "taxa_falsa_aceitacao_intrusos": float(intrusos_aceitos.mean()),
            "pontuacao": None,
        }
        if funcao_pontuacao is not None:
            metricas["pontuacao"] = float(funcao_pontuacao(metricas))
        resultados.append(metricas)
    return resultados


def _corrigir_iluminacao(cinza):
    """Achata sombras lentas e recupera contraste local de tinta pouco marcada."""
    altura, largura = cinza.shape
    sigma = max(8.0, min(altura, largura) / 24.0)
    fundo = cv2.GaussianBlur(cinza, (0, 0), sigmaX=sigma, sigmaY=sigma)
    referencia = float(np.median(fundo))
    corrigida = cv2.divide(cinza, np.maximum(fundo, 1), scale=referencia)
    corrigida = np.clip(corrigida, 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(corrigida)


def _limiarizar(cinza, config):
    if config.metodo_limiar == "otsu":
        tipo = cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        _, binaria = cv2.threshold(cinza, 0, 255, tipo)
    elif config.metodo_limiar == "adaptativo":
        lado = max(15, min(cinza.shape) // 18)
        if lado % 2 == 0:
            lado += 1
        maior_lado = min(cinza.shape)
        if maior_lado % 2 == 0:
            maior_lado -= 1
        lado = max(3, min(lado, maior_lado))
        binaria = cv2.adaptiveThreshold(
            cinza, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, lado, config.limiar_adaptativo,
        )
    else:
        raise ValueError("metodo_limiar deve ser 'otsu' ou 'adaptativo'")

    if config.polaridade == "escuro":
        pass
    elif config.polaridade == "auto":
        # A saída deve manter tinta como primeiro plano branco.
        if np.count_nonzero(binaria) > binaria.size // 2:
            binaria = cv2.bitwise_not(binaria)
    elif config.polaridade == "claro":
        binaria = cv2.bitwise_not(binaria)
    else:
        raise ValueError("polaridade deve ser 'escuro', 'claro' ou 'auto'")
    return binaria


def _unir_fragmentos(componentes, config, altura_tipica):
    """Une fragmentos próximos sem permitir que a caixa cresça até outro dígito."""
    pais = list(range(len(componentes)))
    membros = {i: [i] for i in range(len(componentes))}

    def raiz(i):
        while pais[i] != i:
            pais[i] = pais[pais[i]]
            i = pais[i]
        return i

    def caixa(indices):
        xs = [componentes[i]["bbox"][0] for i in indices]
        ys = [componentes[i]["bbox"][1] for i in indices]
        x1 = [componentes[i]["bbox"][0] + componentes[i]["bbox"][2] for i in indices]
        y1 = [componentes[i]["bbox"][1] + componentes[i]["bbox"][3] for i in indices]
        return min(xs), min(ys), max(x1) - min(xs), max(y1) - min(ys)

    for i, a in enumerate(componentes):
        ax, ay, aw, ah = a["bbox"]
        for j in range(i + 1, len(componentes)):
            ri, rj = raiz(i), raiz(j)
            if ri == rj:
                continue
            bx, by, bw, bh = componentes[j]["bbox"]
            sobreposicao = max(0, min(ax + aw, bx + bw) - max(ax, bx))
            proporcao = sobreposicao / max(1, min(aw, bw))
            sobreposicao_y = max(0, min(ay + ah, by + bh) - max(ay, by))
            fracao_sobreposicao_y = sobreposicao_y / max(1, min(ah, bh))
            folga = max(by - (ay + ah), ay - (by + bh), 0)
            folga_maxima = max(2, round(altura_tipica * config.folga_fragmentos))
            centro_x_a, centro_x_b = ax + aw / 2, bx + bw / 2
            centros_proximos = abs(centro_x_a - centro_x_b) <= max(altura_tipica * 0.28, max(aw, bw) * 0.45)
            if (
                proporcao >= config.sobreposicao_fragmentos
                and fracao_sobreposicao_y <= 0.30
                and folga <= folga_maxima
                and centros_proximos
            ):
                novos_membros = membros[ri] + membros[rj]
                _, _, largura, altura = caixa(novos_membros)
                max_largura = max(altura_tipica * 1.35, max(componentes[k]["bbox"][2] for k in novos_membros) * 1.8)
                max_altura = max(altura_tipica * 3.8, max(componentes[k]["bbox"][3] for k in novos_membros) * 3.2)
                if largura <= max_largura and altura <= max_altura:
                    pais[rj] = ri
                    membros[ri] = novos_membros
                    del membros[rj]

    grupos = {}
    for i, componente in enumerate(componentes):
        grupo = raiz(i)
        grupos.setdefault(grupo, []).append(componente)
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


def _dividir_por_vales(componente, config, altura_tipica, area_minima):
    """Divide uma caixa excessivamente larga só se cada pedaço parecer um dígito."""
    mascara = componente["mascara"]
    h, w = mascara.shape
    if w <= h * 0.85:
        return [componente]
    projecao = np.count_nonzero(mascara, axis=0)
    limite = max(1, int(np.ceil(h * config.limiar_vale_projecao)))
    vales = np.flatnonzero(projecao <= limite)
    cortes = []
    for valor in vales:
        if valor <= max(2, round(altura_tipica * 0.08)) or valor >= w - max(3, round(altura_tipica * 0.08)):
            continue
        if not cortes or valor > cortes[-1][-1] + 1:
            cortes.append([int(valor)])
        else:
            cortes[-1].append(int(valor))
    candidatos = [int(np.mean(v)) for v in cortes]
    if not candidatos:
        return [componente] if w <= max(h * 1.2, altura_tipica * 1.35) else []

    limites = [0] + candidatos + [w]
    partes = []
    x0, y0, _, _ = componente["bbox"]
    for esquerda, direita in zip(limites, limites[1:]):
        sub = mascara[:, esquerda:direita]
        ys, xs = np.nonzero(sub)
        if len(xs) < area_minima or not len(xs):
            return []
        xa, xb = int(xs.min()), int(xs.max()) + 1
        ya, yb = int(ys.min()), int(ys.max()) + 1
        largura, altura = xb - xa, yb - ya
        if altura < altura_tipica * 0.42 or largura > altura_tipica * 1.35:
            return []
        partes.append({
            "bbox": (x0 + esquerda + xa, y0 + ya, xb - xa, yb - ya),
            "mascara": sub[ya:yb, xa:xb].copy(),
            "ids": list(componente["ids"]),
        })
    if len(partes) > 1:
        return partes
    return []


def _normalizar(mascara):
    ys, xs = np.nonzero(mascara)
    if not len(xs):
        return np.zeros((28, 28), dtype=np.float32)
    recorte = mascara[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = recorte.shape
    escala = 20.0 / max(h, w)
    nw, nh = max(1, round(w * escala)), max(1, round(h * escala))
    interpolacao = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
    redimensionada = cv2.resize(recorte, (nw, nh), interpolation=interpolacao)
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


def _agrupar_por_linha(candidatos):
    """Agrupa por sobreposição vertical e proximidade relativa à altura dos dígitos."""
    linhas = []
    for candidato in sorted(candidatos, key=lambda c: (c["bbox"][1] + c["bbox"][3] / 2, c["bbox"][0])):
        _, y, _, h = candidato["bbox"]
        centro = y + h / 2
        melhores = []
        for indice, linha in enumerate(linhas):
            sobreposicao = max(0, min(y + h, linha["y1"]) - max(y, linha["y0"]))
            fracao_sobreposicao = sobreposicao / max(1, min(h, linha["altura"]))
            similaridade_altura = min(h, linha["altura"]) / max(h, linha["altura"])
            distancia = abs(centro - linha["centro"])
            proximidade = distancia / max(h, linha["altura"])
            if (fracao_sobreposicao >= 0.35 and similaridade_altura >= 0.55) or proximidade <= 0.38:
                melhores.append((proximidade, -fracao_sobreposicao, indice))
        if not melhores:
            linhas.append({"centros": [centro], "centro": centro, "y0": y, "y1": y + h, "altura": h, "itens": [candidato]})
        else:
            _, _, indice = min(melhores)
            linha = linhas[indice]
            linha["itens"].append(candidato)
            linha["centros"].append(centro)
            linha["centro"] = float(np.median(linha["centros"]))
            linha["y0"] = min(linha["y0"], y)
            linha["y1"] = max(linha["y1"], y + h)
            linha["altura"] = float(np.median([item["bbox"][3] for item in linha["itens"]]))
    linhas.sort(key=lambda linha: linha["centro"])
    return linhas


def processar_quadro(quadro, roi=None, configuracao=CONFIGURACAO, classificador=None):
    """Processa quadro e classifica candidatos em lote quando há classificador.

    `roi` é (x, y, largura, altura) nas coordenadas do quadro de entrada.
    Candidatos incluem `recorte`, `bbox`, `linha`, `ordem_leitura` e `id`.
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
    if configuracao.corrigir_iluminacao:
        cinza = _corrigir_iluminacao(cinza)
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
    componentes, componentes_brutos, rejeitados = [], [], []
    area_roi = binaria.size
    menor_dimensao = min(binaria.shape)
    area_minima = max(configuracao.area_minima, int(round(area_roi * configuracao.area_minima_fracao)))
    altura_minima = max(configuracao.altura_minima, int(round(menor_dimensao * 0.008)))
    largura_minima = max(configuracao.largura_minima, int(round(menor_dimensao * 0.003)))
    area_maxima = int(area_roi * configuracao.area_maxima_fracao)
    altura_maxima = max(altura_minima, int(h_roi * configuracao.altura_maxima_fracao))
    altura_maxima_pre = max(altura_minima, int(h_roi * configuracao.altura_pre_maxima_fracao))
    largura_maxima_pre = max(largura_minima, int(w_roi * configuracao.largura_pre_maxima_fracao))
    for indice in range(1, numero):
        x, y, w, h, area_componente = map(int, stats[indice])
        bbox = (x + x_roi, y + y_roi, w, h)
        fracao_caixa_roi = (w * h) / max(1, area_roi)
        mascara = np.where(rotulos[y:y + h, x:x + w] == indice, 255, 0).astype(np.uint8)
        bruto = {"id": indice, "bbox": bbox, "area": area_componente}
        componentes_brutos.append(bruto)
        if h > altura_maxima_pre:
            rejeitados.append({**bruto, "motivo": "altura_maior_que_limite"})
            continue
        if w > largura_maxima_pre:
            rejeitados.append({**bruto, "motivo": "largura_maior_que_limite"})
            continue
        if fracao_caixa_roi > configuracao.area_caixa_pre_maxima_fracao:
            rejeitados.append({**bruto, "motivo": "caixa_ocupa_parcela_excessiva_da_roi"})
            continue
        componentes.append({"bbox": (x, y, w, h), "mascara": mascara, "ids": [indice], "area": area_componente})
    tempos["componentes_segundos"] = perf_counter() - t

    t = perf_counter()
    alturas_validas = [
        c["bbox"][3] for c in componentes
        if c["area"] >= area_minima
        and c["bbox"][3] >= altura_minima
        and c["bbox"][2] / max(c["bbox"][3], 1) <= configuracao.proporcao_maxima
    ]
    altura_tipica = float(np.percentile(alturas_validas, 70)) if alturas_validas else float(max(altura_minima, menor_dimensao * 0.12))
    altura_tipica = max(float(altura_minima), altura_tipica)
    largura_maxima = max(
        largura_minima,
        int(min(w_roi * configuracao.largura_maxima_fracao, altura_tipica * 1.75)),
    )
    if configuracao.unir_fragmentos:
        grupos = _unir_fragmentos(componentes, configuracao, altura_tipica)
    else:
        grupos = componentes
    candidatos_brutos = []
    for grupo in grupos:
        if configuracao.dividir_componentes:
            partes = _dividir_por_vales(grupo, configuracao, altura_tipica, area_minima)
        else:
            partes = [grupo]
        x, y, w, h = grupo["bbox"]
        if not partes:
            rejeitados.append({"id": grupo["ids"], "bbox": (x + x_roi, y + y_roi, w, h), "area": int(np.count_nonzero(grupo["mascara"])), "motivo": "componente_largo_sem_divisao_confiavel"})
            continue
        for parte in partes:
            px, py, pw, ph = parte["bbox"]
            area_parte = int(np.count_nonzero(parte["mascara"]))
            proporcao = pw / max(ph, 1)
            motivo = None
            if area_parte < area_minima:
                motivo = "area_menor_que_minima"
            elif area_parte > area_maxima:
                motivo = "area_maior_que_limite"
            elif ph < altura_minima:
                motivo = "altura_menor_que_minima"
            elif pw < largura_minima:
                motivo = "largura_menor_que_minima"
            elif ph > altura_maxima:
                motivo = "altura_maior_que_limite"
            elif pw > largura_maxima:
                motivo = "largura_maior_que_limite"
            elif (pw * ph) / max(1, area_roi) > configuracao.area_caixa_maxima_fracao:
                motivo = "caixa_ocupa_parcela_excessiva_da_roi"
            elif proporcao < configuracao.proporcao_minima or proporcao > configuracao.proporcao_maxima:
                motivo = "proporcao_fora_dos_limites"
            if motivo:
                rejeitados.append({"id": parte["ids"], "bbox": (px + x_roi, py + y_roi, pw, ph), "area": area_parte, "motivo": motivo})
            else:
                candidatos_brutos.append(parte)

    componentes_agrupados = [
        {"bbox": (g["bbox"][0] + x_roi, g["bbox"][1] + y_roi, g["bbox"][2], g["bbox"][3]), "ids": g["ids"]}
        for g in grupos
    ]
    componentes_filtrados = [
        {"bbox": (c["bbox"][0] + x_roi, c["bbox"][1] + y_roi, c["bbox"][2], c["bbox"][3]), "ids": c["ids"]}
        for c in candidatos_brutos
    ]
    linhas = _agrupar_por_linha(candidatos_brutos)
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
    tempos["total_segmentacao_segundos"] = sum(tempos.values())
    if not 0.0 <= configuracao.limiar_aceitacao <= 1.0:
        raise ValueError("limiar_aceitacao deve estar entre 0 e 1")
    nome_modelo = getattr(classificador, "nome", MODELO) if classificador is not None else "nenhum"
    rejeitados_confianca, sequencias = [], {}
    aceitos = 0
    if classificador is not None and candidatos:
        predicoes, tempos["inferencia_segundos"] = classificador.classificar(
            [candidato["recorte"] for candidato in candidatos]
        )
        for candidato, (digito, confianca) in zip(candidatos, predicoes):
            aceito = confianca >= configuracao.limiar_aceitacao
            candidato["classe_prevista"] = digito
            candidato["aceito"] = aceito
            candidato["digito"] = int(digito) if aceito else "?"
            candidato["confianca"] = confianca
            if aceito:
                aceitos += 1
            else:
                rejeitados_confianca.append({
                    "id": candidato["id"],
                    "bbox": candidato["bbox"],
                    "classe_prevista": int(digito),
                    "confianca": float(confianca),
                    "motivo": "confianca_abaixo_limiar_chow",
                })
            sequencias.setdefault(candidato["linha"], []).append(str(candidato["digito"]))
    elif classificador is not None:
        tempos["inferencia_segundos"] = 0.0
    contagens = {
        "brutos": len(componentes_brutos),
        "filtrados": len(componentes_filtrados),
        "enviados_modelo": len(candidatos) if classificador is not None else 0,
        "aceitos": aceitos,
        "rejeitados_geometricos": len(rejeitados),
        "rejeitados_confianca": len(rejeitados_confianca),
    }
    tempos["total_segundos"] = tempos["total_segmentacao_segundos"] + tempos["inferencia_segundos"] if classificador is not None else tempos["total_segmentacao_segundos"]

    depuracao = {
        "original": original,
        "roi": (x_roi, y_roi, w_roi, h_roi),
        "cinza_preprocessada": cinza,
        "binarizada": binaria,
        "componentes": rotulos,
        "componentes_brutos": componentes_brutos,
        "componentes_filtrados": componentes_filtrados,
        "componentes_agrupados": componentes_agrupados,
        "candidatos": candidatos,
        "rejeitados": rejeitados,
        "rejeitados_geometricos": rejeitados,
        "rejeitados_confianca": rejeitados_confianca,
        "contagens": contagens,
        "metodo_limiar": configuracao.metodo_limiar,
        "modelo": nome_modelo,
        "limiar_aceitacao": configuracao.limiar_aceitacao,
    }
    return {
        "candidatos": candidatos,
        "rejeitados": rejeitados,
        "rejeitados_geometricos": rejeitados,
        "rejeitados_confianca": rejeitados_confianca,
        "tempos": tempos,
        "contagens": contagens,
        "metodo_limiar": configuracao.metodo_limiar,
        "modelo": nome_modelo,
        "limiar_aceitacao": configuracao.limiar_aceitacao,
        "sequencias": {linha: "".join(digitos) for linha, digitos in sequencias.items()},
        "depuracao": depuracao,
    }


def _texto_sequencias(resultados):
    if not resultados.get("sequencias"):
        return "Sequência: (nenhum dígito)"
    return " | ".join(
        f"L{linha + 1}: {sequencia}"
        for linha, sequencia in sorted(resultados["sequencias"].items())
    )


def _imagem_anotada(resultados, fps=None):
    original = resultados["depuracao"]["original"].copy()
    x, y, w, h = resultados["depuracao"]["roi"]
    cv2.rectangle(original, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.rectangle(original, (0, 0), (original.shape[1], 104), (255, 255, 255), thickness=-1)
    for candidato in resultados["candidatos"]:
        x, y, w, h = candidato["bbox"]
        aceito = candidato.get("aceito")
        cor = (0, 165, 255) if aceito is False else (0, 220, 0)
        cv2.rectangle(original, (x, y), (x + w, y + h), cor, 2)
        if aceito is False:
            legenda = f"? ({candidato['confianca']:.0%})"
        elif aceito is True:
            legenda = f"{candidato['digito']} ({candidato['confianca']:.0%})"
        else:
            legenda = f"candidato {candidato['ordem_leitura'] + 1}"
        cv2.putText(original, legenda, (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 2)
    for rejeitado in resultados["rejeitados"]:
        x, y, w, h = rejeitado["bbox"]
        cv2.rectangle(original, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(original, "G", (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    linha_info = f"Inferência: {resultados['tempos'].get('inferencia_segundos', 0.0) * 1000:.2f} ms"
    if fps is not None:
        linha_info += f" | FPS: {fps:.1f}"
    contagens = resultados["contagens"]
    linha_contagens = (
        f"Limiar: {resultados['metodo_limiar']} (T) | brutos: {contagens['brutos']} | "
        f"filtrados: {contagens['filtrados']} | enviados à {resultados['modelo'].upper()}: {contagens['enviados_modelo']}"
    )
    linha_rejeicoes = (
        f"Aceitos: {contagens['aceitos']} | Geométricos: {contagens['rejeitados_geometricos']} (vermelho) | "
        f"Chow: {contagens['rejeitados_confianca']} (laranja), limiar {resultados['limiar_aceitacao']:.0%}"
    )
    cv2.putText(original, _texto_sequencias(resultados), (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
    cv2.putText(original, linha_info, (8, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
    cv2.putText(original, linha_contagens, (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1)
    cv2.putText(original, linha_rejeicoes, (8, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (20, 20, 20), 1)
    return original


def _mostrar_depura(resultados, fps=None):
    debug = resultados["depuracao"]
    componentes = _imagem_anotada(resultados, fps)
    x_roi, y_roi, w_roi, h_roi = debug["roi"]
    brutos = debug["original"][y_roi:y_roi + h_roi, x_roi:x_roi + w_roi].copy()
    cv2.putText(brutos, f"Componentes brutos: {resultados['contagens']['brutos']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    for item in debug["componentes_brutos"]:
        x, y, w, h = item["bbox"]
        cv2.rectangle(brutos, (x - x_roi, y - y_roi), (x - x_roi + w, y - y_roi + h), (0, 200, 255), 1)

    agrupados = cv2.cvtColor(debug["binarizada"], cv2.COLOR_GRAY2BGR)
    for item in debug["componentes_filtrados"]:
        x, y, w, h = item["bbox"]
        cv2.rectangle(agrupados, (x - x_roi, y - y_roi), (x - x_roi + w, y - y_roi + h), (0, 200, 0), 2)
    cv2.putText(agrupados, f"Componentes filtrados: {resultados['contagens']['filtrados']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    for item in resultados["rejeitados"]:
        x, y, w, h = item["bbox"]
        cv2.rectangle(agrupados, (x - x_roi, y - y_roi), (x - x_roi + w, y - y_roi + h), (0, 0, 255), 1)
    for item in resultados["rejeitados_confianca"]:
        x, y, w, h = item["bbox"]
        cv2.rectangle(agrupados, (x - x_roi, y - y_roi), (x - x_roi + w, y - y_roi + h), (0, 165, 255), 2)

    candidatos = resultados["candidatos"]
    colunas, celula = 8, 72
    numero_linhas = max(1, int(np.ceil(len(candidatos) / colunas)))
    recortes = np.full((numero_linhas * celula + 24, colunas * celula, 3), 32, dtype=np.uint8)
    cv2.putText(recortes, f"Enviados à {resultados['modelo'].upper()}: {resultados['contagens']['enviados_modelo']}", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    for i, item in enumerate(candidatos):
        linha, coluna = divmod(i, colunas)
        imagem = cv2.resize((item["recorte"] * 255).astype(np.uint8), (56, 56), interpolation=cv2.INTER_NEAREST)
        y, x = linha * celula + 26, coluna * celula + 8
        recortes[y:y + 56, x:x + 56] = cv2.cvtColor(imagem, cv2.COLOR_GRAY2BGR)
        cor = (0, 165, 255) if item.get("aceito") is False else (0, 220, 0)
        cv2.rectangle(recortes, (x - 2, y - 2), (x + 57, y + 57), cor, 2)
        rotulo = f"{item['digito']} {item['confianca']:.0%}" if "digito" in item else f"L{item['linha'] + 1} #{item['ordem_leitura'] + 1}"
        cv2.putText(recortes, rotulo, (coluna * celula + 3, linha * celula + 93), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    cv2.imshow("Reconhecimento", componentes)
    cv2.imshow("Cinza pré-processada", debug["cinza_preprocessada"])
    cv2.imshow("Binarizada", debug["binarizada"])
    cv2.imshow("Componentes brutos", brutos)
    cv2.imshow("Componentes filtrados", agrupados)
    cv2.imshow("Recortes finais enviados ao modelo", recortes)


def _selecionar_roi(quadro):
    selecionada = cv2.selectROI("Selecione a ROI e pressione ENTER", quadro, False, False)
    cv2.destroyWindow("Selecione a ROI e pressione ENTER")
    if selecionada[2] > 0 and selecionada[3] > 0:
        return tuple(map(int, selecionada))
    return ROI_FIXA


def executar(fonte=FONTE, depuracao=DEPURACAO, roi_interativa=ROI_INTERATIVA, classificador=None):
    """Abre imagem, webcam ou vídeo com o mesmo pipeline de reconhecimento."""
    if classificador is None:
        classificador = Classificador()
    metodo_limiar_atual = METODO_LIMIAR
    if isinstance(fonte, (str, Path)):
        caminho = str(fonte)
        imagem = cv2.imread(caminho)
        if imagem is not None:
            roi = ROI_FIXA
            if roi_interativa:
                roi = _selecionar_roi(imagem)
            while True:
                config = replace(CONFIGURACAO, metodo_limiar=metodo_limiar_atual)
                inicio = perf_counter()
                resultado = processar_quadro(imagem, roi, configuracao=config, classificador=classificador)
                duracao = perf_counter() - inicio
                resultado["fps"] = 1.0 / duracao if duracao else 0.0
                if depuracao:
                    _mostrar_depura(resultado, resultado["fps"])
                else:
                    cv2.imshow("Reconhecimento", _imagem_anotada(resultado, resultado["fps"]))
                tecla = cv2.waitKey(0) & 0xFF
                if tecla != ord("t"):
                    break
                metodo_limiar_atual = "adaptativo" if metodo_limiar_atual == "otsu" else "otsu"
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
            inicio = perf_counter()
            config = replace(CONFIGURACAO, metodo_limiar=metodo_limiar_atual)
            resultados = processar_quadro(quadro, roi, configuracao=config, classificador=classificador)
            duracao = perf_counter() - inicio
            resultados["fps"] = 1.0 / duracao if duracao else 0.0
            cv2.imshow("Reconhecimento", _imagem_anotada(resultados, resultados["fps"]))
            if depuracao:
                _mostrar_depura(resultados, resultados["fps"])
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("f"):
                while True:
                    congelado = _imagem_anotada(resultados, resultados["fps"])
                    cv2.putText(congelado, "CONGELADO | F retoma | T alterna limiar | Q encerra", (8, congelado.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 255), 2)
                    cv2.imshow("Reconhecimento", congelado)
                    if depuracao:
                        _mostrar_depura(resultados, resultados["fps"])
                    tecla_congelada = cv2.waitKey(0) & 0xFF
                    if tecla_congelada == ord("q"):
                        tecla = tecla_congelada
                        break
                    if tecla_congelada == ord("f"):
                        break
                    if tecla_congelada == ord("t"):
                        metodo_limiar_atual = "adaptativo" if metodo_limiar_atual == "otsu" else "otsu"
                        config = replace(CONFIGURACAO, metodo_limiar=metodo_limiar_atual)
                        inicio = perf_counter()
                        resultados = processar_quadro(quadro, roi, configuracao=config, classificador=classificador)
                        duracao = perf_counter() - inicio
                        resultados["fps"] = 1.0 / duracao if duracao else 0.0
            if tecla == ord("q"):
                break
            if tecla == ord("t"):
                metodo_limiar_atual = "adaptativo" if metodo_limiar_atual == "otsu" else "otsu"
    finally:
        captura.release()
        cv2.destroyAllWindows()
    return resultados


if __name__ == "__main__":
    executar()
