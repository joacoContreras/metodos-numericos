"""Pruebas unitarias y de consola para diferenciacion-finita.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))


def cargar_modulo():
    spec = importlib.util.spec_from_file_location(
        "diferenciacion_finita", RAIZ / "diferenciacion-finita.py"
    )
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


DF = cargar_modulo()


class DiferenciacionYIntegracionFinita(unittest.TestCase):
    def test_derivada_exacta_para_cuadraticas_en_malla_desigual(self):
        xs = [-0.5, 0.0, 0.3, 1.1, 2.5]
        fs = [3.0 * x * x - 2.0 * x + 5.0 for x in xs]
        filas = DF.derivadas_segundo_orden_tabla(xs, fs)
        for fila in filas:
            esperado = 6.0 * fila["x"] - 2.0
            self.assertAlmostEqual(fila["df"], esperado, places=11)

    def test_simpson_1_3_y_3_8_exactos_para_grado_respectivo(self):
        # Con x^2, Simpson 1/3 (incluso desigual) es exacto.
        xs_desigual = [0.0, 0.2, 1.0, 1.3, 2.0]
        ys_cuad = [x**2 for x in xs_desigual]
        res_13 = DF.integrar_simpson_1_3_compuesto(
            xs_desigual, ys_cuad, permitir_desiguales=True, mostrar_pasos=False
        )
        self.assertAlmostEqual(res_13["integral"], 8.0 / 3.0, places=11)

        # Con x^3 en 4 nodos desiguales, cúbica desigual es exacta.
        xs_cub = [0.0, 0.2, 1.0, 1.5]
        ys_cub = [x**3 for x in xs_cub]
        res_38 = DF.integrar_simpson_3_8_compuesto(
            xs_cub, ys_cub, permitir_desiguales=True, mostrar_pasos=False
        )
        self.assertAlmostEqual(res_38["integral"], (1.5**4) / 4.0, places=11)

        # Con malla uniforme y n=6 (múltiplo de 3), Simpson 3/8 es exacto para x^3.
        xs_unif = [i * 0.5 for i in range(7)]
        ys_unif = [x**3 for x in xs_unif]
        res_38_unif = DF.integrar_simpson_3_8_compuesto(
            xs_unif, ys_unif, mostrar_pasos=False
        )
        self.assertAlmostEqual(res_38_unif["integral"], (3.0**4) / 4.0, places=11)

    def test_simpson_1_3_politica_impar_y_validaciones(self):
        xs = [0.0, 0.5, 1.0, 1.5]
        ys = [x**3 for x in xs]
        with self.assertRaises(ValueError):
            DF.integrar_simpson_1_3_compuesto(
                xs, ys, politica_impar="error", mostrar_pasos=False
            )
        res_38 = DF.integrar_simpson_1_3_compuesto(
            xs, ys, politica_impar="3/8", mostrar_pasos=False
        )
        self.assertAlmostEqual(res_38["integral"], (1.5**4) / 4.0, places=11)

        with self.assertRaises(ValueError):
            DF.integrar_simpson_1_3_compuesto(
                [0.0, 0.2, 1.0], [0.0, 0.04, 1.0],
                permitir_desiguales=False, mostrar_pasos=False
            )

    def test_problema_2_todos_los_metodos(self):
        r_trap = DF.resolver_problema_2_ejemplo("trapecio", mostrar_pasos=False)
        r_s13 = DF.resolver_problema_2_ejemplo(
            "simpson_1_3", politica_impar="trapecio", mostrar_pasos=False
        )
        r_s38 = DF.resolver_problema_2_ejemplo("simpson_3_8", mostrar_pasos=False)
        self.assertAlmostEqual(r_trap["integral"], 9.379708333333334, places=10)
        self.assertAlmostEqual(r_s13["integral"], 9.323166666666666, places=10)
        self.assertAlmostEqual(r_s38["integral"], 9.324442708333334, places=10)
        self.assertAlmostEqual(
            DF.trapecio_compuesto_discreto(
                [0.0, 0.5, 1.0], [0.0, 0.25, 1.0]
            ),
            0.375,
        )

    def test_consola_interactiva_pasos_tabla_y_metodos(self):
        casos = [
            (["3", "4", "1", "s"], ["TABLA DE RESULTADOS", "COMPARACIÓN DE MÉTODOS", "Control de pesos"]),
            (["2", "x^2", "0", "2", "4", "2"], ["TABLA DE RESULTADOS", "SIMPSON 1/3 COMPUESTO", "5.33333333333"]),
            (["1", "4", "0", "0", "0.2", "0.008", "1", "1", "1.5", "3.375", "3", "s"], ["Cúbica desigual", "3.98725961538"]),
        ]
        for entradas, esperados in casos:
            with self.subTest(entradas=entradas):
                proc = subprocess.run(
                    [sys.executable, str(RAIZ / "diferenciacion-finita.py")],
                    input="\n".join(entradas) + "\n",
                    text=True,
                    capture_output=True,
                    cwd=RAIZ,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn("Error:", proc.stdout)
                for texto in esperados:
                    self.assertIn(texto, proc.stdout)


if __name__ == "__main__":
    unittest.main()
