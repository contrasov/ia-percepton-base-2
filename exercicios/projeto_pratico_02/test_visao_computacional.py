"""Verificações sintéticas do pipeline de visão computacional do PP02."""

import unittest
from dataclasses import replace

import numpy as np

from exercicios.projeto_pratico_02.visao_computacional import CONFIGURACAO, processar_quadro


class VerificacoesPipeline(unittest.TestCase):
    def setUp(self):
        self.config = replace(CONFIGURACAO, tamanho_blur=1, operacoes_morfologicas=())

    def test_quadro_vazio(self):
        quadro = np.full((100, 120, 3), 255, dtype=np.uint8)
        resultado = processar_quadro(quadro, configuracao=self.config)
        self.assertEqual(resultado["candidatos"], [])
        self.assertEqual(resultado["rejeitados"], [])
        self.assertGreaterEqual(resultado["tempos"]["total_segundos"], 0)

    def test_mancha_residual_rejeitada_com_motivo_e_bbox_na_roi(self):
        quadro = np.full((100, 120, 3), 255, dtype=np.uint8)
        quadro[35:37, 55:57] = 0
        roi = (30, 20, 70, 60)
        config = replace(self.config, area_minima=8)
        resultado = processar_quadro(quadro, roi, config)
        mancha = next(item for item in resultado["rejeitados"] if item["motivo"] == "area_menor_que_minima")
        self.assertEqual(mancha["bbox"], (55, 35, 2, 2))

    def test_simbolo_intruso_preservado_com_metadados_de_leitura(self):
        quadro = np.full((100, 140, 3), 255, dtype=np.uint8)
        # Um círculo representa um símbolo de forma não digit-like, mas plausível.
        import cv2
        cv2.circle(quadro, (75, 50), 12, (0, 0, 0), thickness=3)
        resultado = processar_quadro(quadro, configuracao=self.config)
        self.assertEqual(len(resultado["candidatos"]), 1)
        candidato = resultado["candidatos"][0]
        self.assertEqual(candidato["bbox"], (61, 36, 29, 29))
        self.assertEqual((candidato["linha"], candidato["ordem_leitura"]), (0, 0))
        self.assertEqual(candidato["recorte"].shape, (28, 28))
        self.assertEqual(candidato["recorte"].dtype, np.float32)
        self.assertGreater(float(candidato["recorte"].max()), 0)

    def test_ordena_por_linha_e_esquerda_para_direita_com_roi(self):
        quadro = np.full((140, 180, 3), 255, dtype=np.uint8)
        quadro[30:65, 95:112] = 0
        quadro[30:65, 45:62] = 0
        quadro[85:120, 70:87] = 0
        resultado = processar_quadro(quadro, roi=(20, 10, 140, 120), configuracao=self.config)
        candidatos = resultado["candidatos"]
        self.assertEqual([c["linha"] for c in candidatos], [0, 0, 1])
        self.assertEqual([c["ordem_leitura"] for c in candidatos], [0, 1, 2])
        self.assertEqual([c["bbox"][0] for c in candidatos], [45, 95, 70])

    def test_separa_componente_unido_em_vale_de_projecao(self):
        quadro = np.full((100, 110, 3), 255, dtype=np.uint8)
        quadro[30:70, 20:38] = 0
        quadro[30:70, 40:58] = 0
        quadro[49:51, 38:40] = 0
        resultado = processar_quadro(quadro, configuracao=self.config)
        self.assertEqual(len(resultado["candidatos"]), 2)
        self.assertLess(resultado["candidatos"][0]["bbox"][0], resultado["candidatos"][1]["bbox"][0])


if __name__ == "__main__":
    unittest.main()
