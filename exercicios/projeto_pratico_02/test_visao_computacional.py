"""Verificações sintéticas do pipeline de visão computacional do PP02."""

import unittest
from dataclasses import replace

import numpy as np

from exercicios.projeto_pratico_02.visao_computacional import (
    CONFIGURACAO,
    _limiarizar,
    avaliar_limiares_chow,
    processar_quadro,
)


class _ClassificadorFalso:
    def __init__(self):
        self.quantidade_recortes = 0

    def classificar(self, recortes):
        self.quantidade_recortes = len(recortes)
        return [(4, 0.94), (2, 0.87), (7, 0.98)], 0.012


class VerificacoesPipeline(unittest.TestCase):
    def setUp(self):
        self.config = replace(CONFIGURACAO, tamanho_blur=1, operacoes_morfologicas=())

    def test_quadro_vazio(self):
        self.assertEqual(CONFIGURACAO.tamanho_blur, 5)
        self.assertEqual(CONFIGURACAO.metodo_limiar, "otsu")
        self.assertEqual(CONFIGURACAO.operacoes_morfologicas, ("fechamento",))
        self.assertTrue(CONFIGURACAO.unir_fragmentos)
        self.assertFalse(CONFIGURACAO.dividir_componentes)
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

    def test_otsu_e_adaptativo_produzem_fundo_preto_e_tinta_branca(self):
        import cv2

        cinza = np.full((100, 140), 235, dtype=np.uint8)
        cv2.rectangle(cinza, (50, 30), (80, 70), 45, thickness=3)

        for metodo in ("otsu", "adaptativo"):
            with self.subTest(metodo=metodo):
                config = replace(self.config, metodo_limiar=metodo)
                binaria = _limiarizar(cinza, config)
                self.assertEqual(int(binaria[10, 10]), 0)
                self.assertEqual(int(binaria[30, 50]), 255)

    def test_adaptativo_preserva_traco_fraco_com_iluminacao_variavel(self):
        import cv2

        altura, largura = 180, 300
        fundo = np.tile(np.linspace(205, 248, largura, dtype=np.uint8), (altura, 1))
        quadro = cv2.cvtColor(fundo, cv2.COLOR_GRAY2BGR)
        cv2.putText(quadro, "7", (110, 135), cv2.FONT_HERSHEY_SIMPLEX, 3, (155, 155, 155), 2, cv2.LINE_AA)
        config = replace(self.config, metodo_limiar="adaptativo")
        resultado = processar_quadro(quadro, configuracao=config)
        self.assertEqual(len(resultado["candidatos"]), 1)
        self.assertEqual(resultado["candidatos"][0]["recorte"].shape, (28, 28))
        self.assertIn("componentes_brutos", resultado["depuracao"])
        self.assertIn("componentes_agrupados", resultado["depuracao"])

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
        config = replace(
            self.config,
            dividir_componentes=True,
            area_maxima_fracao=0.15,
            area_caixa_maxima_fracao=0.20,
            largura_maxima_fracao=0.50,
            altura_maxima_fracao=0.50,
        )
        resultado = processar_quadro(quadro, configuracao=config)
        self.assertEqual(len(resultado["candidatos"]), 2)
        self.assertLess(resultado["candidatos"][0]["bbox"][0], resultado["candidatos"][1]["bbox"][0])

    def test_componente_unido_e_rejeitado_com_divisao_desativada(self):
        quadro = np.full((100, 110, 3), 255, dtype=np.uint8)
        quadro[30:70, 20:38] = 0
        quadro[30:70, 40:58] = 0
        quadro[49:51, 38:40] = 0
        resultado = processar_quadro(quadro, configuracao=self.config)
        self.assertEqual(resultado["candidatos"], [])
        self.assertEqual(resultado["contagens"]["brutos"], 1)
        self.assertEqual(resultado["contagens"]["filtrados"], 0)
        self.assertEqual(resultado["contagens"]["enviados_modelo"], 0)

    def test_classifica_lote_e_monta_sequencias_por_linha(self):
        quadro = np.full((150, 180, 3), 255, dtype=np.uint8)
        quadro[25:60, 25:42] = 0
        quadro[25:60, 55:72] = 0
        quadro[90:125, 80:97] = 0

        classificador = _ClassificadorFalso()
        config = replace(self.config, limiar_aceitacao=0.50)
        resultado = processar_quadro(quadro, configuracao=config, classificador=classificador)

        self.assertEqual(classificador.quantidade_recortes, 3)
        self.assertEqual(resultado["contagens"], {
            "brutos": 3,
            "filtrados": 3,
            "enviados_modelo": 3,
            "aceitos": 3,
            "rejeitados_geometricos": 0,
            "rejeitados_confianca": 0,
        })
        self.assertEqual(resultado["sequencias"], {0: "42", 1: "7"})
        self.assertEqual([c["digito"] for c in resultado["candidatos"]], [4, 2, 7])
        self.assertTrue(all(0 <= c["confianca"] <= 1 for c in resultado["candidatos"]))
        self.assertEqual(resultado["tempos"]["inferencia_segundos"], 0.012)

    def test_une_tres_fragmentos_alinhados_do_digito_sem_unir_vizinho(self):
        quadro = np.full((200, 180, 3), 255, dtype=np.uint8)
        quadro[75:88, 85:99] = 0
        quadro[91:120, 89:99] = 0
        quadro[123:140, 89:99] = 0
        quadro[88:142, 110:120] = 0
        resultado = processar_quadro(quadro, configuracao=self.config)

        self.assertEqual(resultado["contagens"]["brutos"], 4)
        self.assertEqual(len(resultado["candidatos"]), 2)
        fragmento_unido = next(c for c in resultado["candidatos"] if len(c["componentes_origem"]) == 3)
        self.assertEqual(fragmento_unido["bbox"], (85, 75, 14, 65))

    def test_regra_de_chow_mostra_interrogacao_e_conta_rejeicao(self):
        quadro = np.full((150, 180, 3), 255, dtype=np.uint8)
        quadro[25:60, 25:42] = 0
        quadro[25:60, 55:72] = 0
        quadro[90:125, 80:97] = 0
        config = replace(self.config, limiar_aceitacao=0.90)
        resultado = processar_quadro(quadro, configuracao=config, classificador=_ClassificadorFalso())

        self.assertEqual(resultado["contagens"]["aceitos"], 2)
        self.assertEqual(resultado["contagens"]["rejeitados_confianca"], 1)
        self.assertEqual(len(resultado["rejeitados_geometricos"]), 0)
        self.assertEqual(resultado["sequencias"], {0: "4?", 1: "7"})
        rejeitado = resultado["rejeitados_confianca"][0]
        self.assertEqual(rejeitado["classe_prevista"], 2)
        self.assertEqual(rejeitado["motivo"], "confianca_abaixo_limiar_chow")

    def test_avaliacao_limiares_aceita_digitos_e_rejeita_intrusos(self):
        amostra = np.zeros((28, 28), dtype=np.float32)
        metricas = avaliar_limiares_chow(
            _ClassificadorFalso(),
            [amostra, amostra],
            [4, 2],
            [amostra],
            [0.90],
            funcao_pontuacao=lambda m: m["validos_corretos_aceitos"] + m["intrusos_rejeitados"],
        )[0]
        self.assertEqual(metricas["validos_corretos_aceitos"], 1)
        self.assertEqual(metricas["validos_rejeitados"], 1)
        self.assertEqual(metricas["intrusos_aceitos"], 1)
        self.assertEqual(metricas["pontuacao"], 1.0)


if __name__ == "__main__":
    unittest.main()
