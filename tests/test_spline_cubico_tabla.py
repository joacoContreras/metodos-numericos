"""Pruebas unitarias y de consola para spline-cubico-tabla.py."""

from __future__ import annotations

from fractions import Fraction
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import unittest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))


def cargar_modulo(nombre: str, archivo: str):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / archivo)
    modulo = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(modulo)
    return modulo


SCT = cargar_modulo("spline_cubico_tabla", "spline-cubico-tabla.py")
SC_EXACTO = cargar_modulo("spline_cubico_exacto", "spline-cubico.py")


class SplineCubicoTablaTests(unittest.TestCase):
    def test_diferencias_finitas_usa_operadores_locales_de_bajo_orden(self):
        filas = SCT.derivadas_diferencias_finitas(
            [0.0, 1.0, 2.0, 3.0],
            [0.0, 1.0, 4.0, 9.0],
        )

        self.assertEqual([fila["operador"] for fila in filas],
                         ["adelante", "centrada", "centrada", "atrás"])
        self.assertEqual([fila["error_truncamiento"] for fila in filas],
                         ["O(h)", "O(h^2)", "O(h^2)", "O(h)"])
        self.assertEqual([fila["derivada"] for fila in filas], [1.0, 2.0, 4.0, 5.0])

    def test_diferencias_finitas_rechaza_tablas_no_equiespaciadas(self):
        with self.assertRaisesRegex(ValueError, "equiespaciados"):
            SCT.derivadas_diferencias_finitas([0.0, 1.0, 3.0], [0.0, 1.0, 9.0])

    def test_tabla_de_derivadas_se_calcula_desde_las_aproximaciones_spline(self):
        res = SCT.resolver_spline_tabla(
            puntos=[(0.0, 1.0), (1.0, 4.0)],
            h=0.25,
            mostrar_pasos=False,
        )

        derivadas = res["tabla_equiespaciada"]["tabla_derivadas"]
        self.assertEqual(len(derivadas), 5)
        self.assertEqual(
            [fila["operador"] for fila in derivadas],
            ["adelante", "centrada", "centrada", "centrada", "atrás"],
        )
        for fila in derivadas:
            self.assertAlmostEqual(fila["derivada"], 3.0, places=12)

    def test_coincide_con_spline_exacto_en_nodos_no_equiespaciados(self):
        puntos_frac = [
            (Fraction(0), Fraction(1)),
            (Fraction(1, 2), Fraction(2)),
            (Fraction(3, 2), Fraction(-1)),
            (Fraction(3), Fraction(4)),
        ]
        puntos_float = [(float(x), float(y)) for x, y in puntos_frac]

        for cond_ini, cond_fin in [
            ((2, 0), (2, 0)),
            ((1, 1), (1, -2)),
            ((1, Fraction(1, 2)), (2, -3)),
        ]:
            with self.subTest(cond_ini=cond_ini, cond_fin=cond_fin):
                ref = SC_EXACTO.construir_spline(
                    puntos_frac,
                    mostrar_pasos=False,
                    condicion_inicial=(cond_ini[0], Fraction(cond_ini[1])),
                    condicion_final=(cond_fin[0], Fraction(cond_fin[1])),
                )
                res = SCT.resolver_spline_tabla(
                    puntos=puntos_float,
                    h=0.25,
                    condicion_inicial=(cond_ini[0], float(cond_ini[1])),
                    condicion_final=(cond_fin[0], float(cond_fin[1])),
                    mostrar_pasos=False,
                )
                for fila in res["tabla_equiespaciada"]["filas"]:
                    _, esperado = SC_EXACTO.evaluar_spline(ref["tramos"], Fraction(str(fila["x"])))
                    self.assertAlmostEqual(fila["S"], float(esperado), places=11)

    def test_reproduce_cubica_exacta_con_bordes_sujetos(self):
        f = lambda x: 2.0 * x**3 - 3.0 * x**2 + x - 5.0
        df = lambda x: 6.0 * x**2 - 6.0 * x + 1.0
        nodos = [2.4, -0.5, 0.1, 1.3]  # desordenados y no equiespaciados

        res = SCT.resolver_spline_tabla(
            funcion=f,
            x_nodos=nodos,
            h=0.2,
            condicion_inicial=(1, df(-0.5)),
            condicion_final=(1, df(2.4)),
            mostrar_pasos=False,
        )
        filas = res["tabla_equiespaciada"]["filas"]
        self.assertGreater(len(filas), 10)
        for fila in filas:
            self.assertAlmostEqual(fila["S"], fila["exacto"], places=11)
            self.assertLess(fila["error_absoluto"], 1e-11)

    def test_dos_puntos_natural_genera_recta_y_malla_01_llega_al_extremo(self):
        f = lambda x: 3.0 * x + 1.0
        res = SCT.resolver_spline_tabla(
            puntos=[(0.0, 1.0), (1.0, 4.0)],
            h=0.1,
            funcion_exacta=f,
            mostrar_pasos=False,
        )
        xs = res["tabla_equiespaciada"]["malla"]["xs"]
        self.assertEqual(len(xs), 11)
        self.assertAlmostEqual(xs[0], 0.0)
        self.assertAlmostEqual(xs[-1], 1.0)
        for fila in res["tabla_equiespaciada"]["filas"]:
            self.assertAlmostEqual(fila["S"], fila["exacto"], places=12)

    def test_modo_funcion_sin_tabla_manual_y_resumen_errores(self):
        res = SCT.resolver_spline_tabla(
            funcion="exp(x)",
            x_nodos=[0.0, 0.25, 0.8, 1.4, 2.0],
            h=0.5,
            mostrar_pasos=False,
        )
        filas = res["tabla_equiespaciada"]["filas"]
        self.assertEqual([round(f["x"], 6) for f in filas], [0.0, 0.5, 1.0, 1.5, 2.0])
        for fila in filas:
            esperado = math.exp(fila["x"])
            self.assertAlmostEqual(fila["exacto"], esperado, places=12)
            self.assertAlmostEqual(fila["error_verdadero"], esperado - fila["S"], places=12)
            self.assertAlmostEqual(fila["error_absoluto"], abs(esperado - fila["S"]), places=12)
            self.assertAlmostEqual(
                fila["error_porcentual"],
                abs(esperado - fila["S"]) / abs(esperado) * 100.0,
                places=10,
            )
        resumen = res["tabla_equiespaciada"]["resumen"]
        self.assertEqual(resumen["cantidad_evaluados"], 5)
        self.assertEqual(resumen["cantidad_con_exacto"], 5)
        self.assertGreater(resumen["error_maximo"], 0.0)

    def test_tabla_manual_sin_funcion_exacta_muestra_exacto_solo_en_nodos_coincidentes(self):
        res = SCT.resolver_spline_tabla(
            puntos=[(0.0, 0.0), (0.5, 0.5), (1.2, 2.0), (2.0, 1.0)],
            h=0.5,
            mostrar_pasos=False,
        )
        filas = res["tabla_equiespaciada"]["filas"]
        self.assertEqual([round(f["x"], 6) for f in filas], [0.0, 0.5, 1.0, 1.5, 2.0])
        # En x=0.0, x=0.5, x=2.0 coincide con la tabla original
        self.assertEqual(filas[0]["exacto"], 0.0)
        self.assertEqual(filas[0]["error_absoluto"], 0.0)
        self.assertIsNone(filas[0]["error_porcentual"])  # exacto == 0 -> porcentaje indefinido
        self.assertEqual(filas[1]["exacto"], 0.5)
        self.assertLess(filas[1]["error_absoluto"], 1e-12)
        self.assertEqual(filas[4]["exacto"], 1.0)
        # En x=1.0 y x=1.5 no hay valor exacto
        self.assertIsNone(filas[2]["exacto"])
        self.assertIsNone(filas[2]["error_absoluto"])
        self.assertIsNone(filas[3]["exacto"])

    def test_h_no_multiplo_exacto_respeta_equiespaciado(self):
        res = SCT.resolver_spline_tabla(
            puntos=[(0.0, 0.0), (0.4, 0.16), (1.0, 1.0)],
            h=0.3,
            funcion_exacta=lambda x: x * x,
            mostrar_pasos=False,
        )
        xs = res["tabla_equiespaciada"]["malla"]["xs"]
        self.assertEqual([round(x, 6) for x in xs], [0.0, 0.3, 0.6, 0.9])
        self.assertFalse(res["tabla_equiespaciada"]["malla"]["es_multiplo_exacto"])

    def test_validaciones_de_entrada(self):
        with self.assertRaises(ValueError):
            SCT.resolver_spline_tabla(puntos=[(0.0, 1.0)], h=0.5, mostrar_pasos=False)
        with self.assertRaises(ValueError):
            SCT.resolver_spline_tabla(puntos=[(0.0, 1.0), (0.0, 2.0)], h=0.5, mostrar_pasos=False)
        with self.assertRaises(ValueError):
            SCT.resolver_spline_tabla(puntos=[(0.0, 1.0), (1.0, 2.0)], h=0.0, mostrar_pasos=False)
        with self.assertRaises(ValueError):
            SCT.resolver_spline_tabla(
                puntos=[(0.0, 1.0), (1.0, 2.0)],
                h=0.2,
                x_fin=1.5,
                mostrar_pasos=False,
            )

    def test_consola_modo_funcion_imprime_pasos_y_tabla(self):
        entrada = "\n".join([
            "1",                    # Modo 1: función + nodos
            "sin(x)",               # f(x)
            "0 pi/6 pi/2 pi",       # nodos no equiespaciados
            "n",                    # natural
            "pi/4",                 # h
            "",                     # x_inicio defecto
            "",                     # x_fin defecto
        ]) + "\n"
        proc = subprocess.run(
            [sys.executable, str(RAIZ / "spline-cubico-tabla.py")],
            input=entrada,
            text=True,
            capture_output=True,
            check=True,
        )
        salida = proc.stdout
        self.assertIn("1. TABLA DE ENTRADA ORDENADA POR x", salida)
        self.assertIn("NO son equiespaciados", salida)
        self.assertIn("4. ELIMINACIÓN GAUSSIANA", salida)
        self.assertIn("6. CÁLCULO PASO A PASO DE LOS COEFICIENTES DE CADA TRAMO", salida)
        self.assertIn("9. GENERACIÓN PASO A PASO DE LA TABLA EQUIESPACIADA", salida)
        self.assertIn("10. TABLA EQUIESPACIADA CON SPLINE CÚBICO", salida)
        self.assertIn("11. DERIVADAS DEL SPLINE POR DIFERENCIAS FINITAS", salida)
        self.assertIn("Error abs.", salida)
        self.assertIn("Error rel. (%)", salida)

    def test_consola_modo_tabla_manual_con_funcion_exacta(self):
        entrada = "\n".join([
            "2",         # Modo 2: tabla manual
            "4",         # 4 puntos
            "0 1",
            "0.3 1.3498588",
            "1.1 3.0041660",
            "2 7.3890561",
            "exp(x)",    # función exacta opcional
            "n",         # natural
            "0.5",       # h
            "",          # x_inicio
            "",          # x_fin
        ]) + "\n"
        proc = subprocess.run(
            [sys.executable, str(RAIZ / "spline-cubico-tabla.py")],
            input=entrada,
            text=True,
            capture_output=True,
            check=True,
        )
        salida = proc.stdout
        self.assertIn("10. TABLA EQUIESPACIADA CON SPLINE CÚBICO", salida)
        self.assertIn("Error absoluto máximo", salida)


if __name__ == "__main__":
    unittest.main()
