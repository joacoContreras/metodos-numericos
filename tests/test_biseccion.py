"""Pruebas unitarias y de consola para localizacion-raices-biseccion-funcion.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))


def cargar_biseccion():
    spec = importlib.util.spec_from_file_location(
        "localizacion_raices_biseccion_funcion",
        RAIZ / "localizacion-raices-biseccion.py",
    )
    modulo = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(modulo)
    return modulo


class BiseccionFlagsYTablaTests(unittest.TestCase):
    def test_funcion_tabla_lineal_evaluacion_y_validaciones(self):
        mod = cargar_biseccion()
        # Puntos desordenados intencionalmente
        tabla = mod.FuncionTablaLineal([(2.0, 2.0), (0.0, -2.0), (1.0, 0.0)])
        self.assertEqual(tabla.xs, [0.0, 1.0, 2.0])
        self.assertAlmostEqual(tabla.evaluar(0.5), -1.0, places=12)
        self.assertAlmostEqual(tabla.evaluar(1.0), 0.0, places=12)
        self.assertAlmostEqual(tabla.evaluar(1.75), 1.5, places=12)

        xs = np.array([-0.5, 0.0, 0.5, 1.5, 2.5])
        ys = tabla.evaluar_vector(xs)
        self.assertTrue(math.isnan(ys[0]))
        self.assertAlmostEqual(ys[1], -2.0, places=12)
        self.assertAlmostEqual(ys[2], -1.0, places=12)
        self.assertAlmostEqual(ys[3], 1.0, places=12)
        self.assertTrue(math.isnan(ys[4]))

        with self.assertRaises(ValueError):
            tabla.evaluar(-0.1)
        with self.assertRaises(ValueError):
            mod.FuncionTablaLineal([(1.0, 0.0)])
        with self.assertRaises(ValueError):
            mod.FuncionTablaLineal([(1.0, 0.0), (1.0, 2.0)])

    def test_entrada_en_codigo_con_funcion_texto_y_callable(self):
        mod = cargar_biseccion()
        salida = io.StringIO()
        with tempfile.TemporaryDirectory() as tmpdir:
            ruta_img = str(Path(tmpdir) / "biseccion_func.png")
            with (
                mock.patch.object(mod, "USAR_ENTRADA_EN_CODIGO", True),
                mock.patch.object(mod, "USAR_TABLA", False),
                mock.patch.object(mod, "FUNCION_EN_CODIGO", "x^3 - x - 2"),
                mock.patch.object(mod, "A_EN_CODIGO", 1.0),
                mock.patch.object(mod, "B_EN_CODIGO", 2.0),
                mock.patch.object(mod, "TOL_EN_CODIGO", 1e-6),
                mock.patch.object(mod, "MAX_ITER_EN_CODIGO", 100),
                mock.patch.object(mod, "RAIZ_EXACTA_EN_CODIGO", None),
                mock.patch.object(mod, "GUARDAR_GRAFICO_EN_CODIGO", ruta_img),
                mock.patch.object(mod, "MOSTRAR_GRAFICO_EN_CODIGO", False),
                contextlib.redirect_stdout(salida),
            ):
                res = mod.ejecutar_desde_codigo()

            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["estado"], "convergido")
            self.assertAlmostEqual(res["raiz"], 1.5213797, places=5)
            self.assertTrue(Path(ruta_img).is_file())
            plt.close("all")

        # Callable Python
        salida_py = io.StringIO()
        with (
            mock.patch.object(mod, "USAR_ENTRADA_EN_CODIGO", True),
            mock.patch.object(mod, "USAR_TABLA", False),
            mock.patch.object(mod, "FUNCION_EN_CODIGO", lambda x: x**2 - 2.0),
            mock.patch.object(mod, "A_EN_CODIGO", 1.0),
            mock.patch.object(mod, "B_EN_CODIGO", 2.0),
            mock.patch.object(mod, "TOL_EN_CODIGO", "1e-6"),
            mock.patch.object(mod, "RAIZ_EXACTA_EN_CODIGO", math.sqrt(2.0)),
            mock.patch.object(mod, "GUARDAR_GRAFICO_EN_CODIGO", None),
            mock.patch.object(mod, "MOSTRAR_GRAFICO_EN_CODIGO", False),
            contextlib.redirect_stdout(salida_py),
        ):
            res_py = mod.ejecutar_desde_codigo()

        self.assertIsNotNone(res_py)
        assert res_py is not None
        self.assertAlmostEqual(res_py["raiz"], math.sqrt(2.0), places=5)

    def test_entrada_en_codigo_con_tabla_y_autodetect_intervalo(self):
        mod = cargar_biseccion()
        # Raíz lineal exacta en el tramo [1.0, 2.0]: recta por (1, -1) y (2, 3) => y=0 en x=1.25
        puntos = [(0.0, -4.0), (1.0, -1.0), (2.0, 3.0), (3.0, 7.0)]
        salida = io.StringIO()
        with tempfile.TemporaryDirectory() as tmpdir:
            ruta_img = str(Path(tmpdir) / "biseccion_tabla.png")
            with (
                mock.patch.object(mod, "USAR_ENTRADA_EN_CODIGO", True),
                mock.patch.object(mod, "USAR_TABLA", True),
                mock.patch.object(mod, "TABLA_EN_CODIGO", puntos),
                mock.patch.object(mod, "A_EN_CODIGO", None),
                mock.patch.object(mod, "B_EN_CODIGO", None),
                mock.patch.object(mod, "TOL_EN_CODIGO", 1e-8),
                mock.patch.object(mod, "MAX_ITER_EN_CODIGO", 100),
                mock.patch.object(mod, "RAIZ_EXACTA_EN_CODIGO", None),
                mock.patch.object(mod, "GUARDAR_GRAFICO_EN_CODIGO", ruta_img),
                mock.patch.object(mod, "MOSTRAR_GRAFICO_EN_CODIGO", False),
                contextlib.redirect_stdout(salida),
            ):
                mod.main()

            self.assertTrue(Path(ruta_img).is_file())
            plt.close("all")

        texto = salida.getvalue()
        self.assertIn("TABLA (INTERPOLACIÓN LINEAL)", texto)
        self.assertIn("1.2500000000", texto)

    def test_entrada_en_codigo_errores_controlados(self):
        mod = cargar_biseccion()
        salida = io.StringIO()
        with (
            mock.patch.object(mod, "USAR_ENTRADA_EN_CODIGO", True),
            mock.patch.object(mod, "USAR_TABLA", False),
            mock.patch.object(mod, "FUNCION_EN_CODIGO", None),
            contextlib.redirect_stdout(salida),
        ):
            mod.main()
        self.assertIn("Error al ejecutar Bisección", salida.getvalue())

        salida_sin_cambio = io.StringIO()
        with (
            mock.patch.object(mod, "USAR_ENTRADA_EN_CODIGO", True),
            mock.patch.object(mod, "USAR_TABLA", True),
            mock.patch.object(mod, "TABLA_EN_CODIGO", [(0.0, 1.0), (1.0, 2.0)]),
            mock.patch.object(mod, "A_EN_CODIGO", None),
            mock.patch.object(mod, "B_EN_CODIGO", None),
            contextlib.redirect_stdout(salida_sin_cambio),
        ):
            mod.main()
        self.assertIn("No se detectó cambio de signo", salida_sin_cambio.getvalue())

    def test_consola_con_funcion_y_con_tabla(self):
        mod = cargar_biseccion()

        # Modo consola con función
        entradas_func = iter([
            "x^2 - 4",  # función
            "1",        # a
            "3",        # b
            "1e-6",     # tol
            "50",       # max_iter
            "",         # raíz exacta (auto)
            "n",        # no guardar gráfico
        ])
        salida_func = io.StringIO()
        with (
            mock.patch.object(mod, "USAR_ENTRADA_EN_CODIGO", False),
            mock.patch.object(mod, "USAR_TABLA", False),
            mock.patch("builtins.input", side_effect=lambda _p="": next(entradas_func)),
            contextlib.redirect_stdout(salida_func),
        ):
            mod.main()
        plt.close("all")
        self.assertIn("2.0000000000", salida_func.getvalue())

        # Modo consola con tabla (acepta intervalo sugerido con Enter)
        entradas_tabla = iter([
            "3",        # cantidad de puntos
            "0 -3",     # punto 0
            "1 -1",     # punto 1
            "2 1",      # punto 2 => raíz en 1.5
            "",         # a (Enter para sugerido = 1)
            "",         # b (Enter para sugerido = 2)
            "",         # tol por defecto
            "",         # max_iter por defecto
            "",         # raíz exacta (auto)
            "n",        # no guardar gráfico
        ])
        salida_tabla = io.StringIO()
        with (
            mock.patch.object(mod, "USAR_ENTRADA_EN_CODIGO", False),
            mock.patch.object(mod, "USAR_TABLA", True),
            mock.patch("builtins.input", side_effect=lambda _p="": next(entradas_tabla)),
            contextlib.redirect_stdout(salida_tabla),
        ):
            mod.main()
        plt.close("all")
        texto_tabla = salida_tabla.getvalue()
        self.assertIn("Subintervalos con cambio de signo o raíz detectados: [1, 2]", texto_tabla)
        self.assertIn("1.5000000000", texto_tabla)


if __name__ == "__main__":
    unittest.main()
