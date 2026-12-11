"""Pruebas numéricas y de consola: python3 -m unittest discover -s tests -v."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from integracion_comun import (
    aplicar_cuadratura, evaluar, parsear_funcion, parsear_numero,
    refinar_malla, regla_legendre,
)


def cargar(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre.replace("-", "_"), RAIZ / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


TRAPECIO = cargar("integracion-trapecio").trapecio
TRAPECIO_COMPUESTO = cargar("integracion-trapecio-compuesto").trapecio_compuesto
SIMPSON = cargar("integracion-simpson-1-3").simpson_1_3
SIMPSON_COMPUESTO = cargar("integracion-simpson-compuesto").simpson_compuesto
GAUSS = cargar("integracion-cuadratura-gauss").cuadratura_gauss
LEGENDRE = cargar("integracion-gauss-legendre").gauss_legendre
METODOS = [TRAPECIO, TRAPECIO_COMPUESTO, SIMPSON, SIMPSON_COMPUESTO, GAUSS, LEGENDRE]


def integral(metodo, *args, **kwargs):
    return metodo(*args, mostrar_pasos=False, **kwargs)["integral"]


class EntradaYValidacion(unittest.TestCase):
    def test_numeros_y_expresiones(self):
        self.assertEqual(parsear_numero("1,25"), 1.25)
        self.assertAlmostEqual(parsear_numero("-1/3"), -1 / 3)
        self.assertEqual(parsear_numero("1e-14"), 1e-14)
        for texto in ("nan", "inf", "1/0", "1e9999"):
            with self.subTest(texto=texto), self.assertRaises(ValueError):
                parsear_numero(texto)
        f = parsear_funcion("sen(pi*x)^2 + cos(pi*x)^2 + ln(e) + 1/2")
        self.assertAlmostEqual(evaluar(f, 0.23), 2.5)

    def test_no_se_ejecutan_expresiones_arbitrarias(self):
        for expresion in ("__import__('os')", "x.__class__", "[x][0]", "lambda: 1",
                          "sum(x)", "True", "sqrt(x, 2)", "2x", "1e999"):
            with self.subTest(expresion=expresion), self.assertRaises(ValueError):
                parsear_funcion(expresion)

    def test_dominio_no_finito_y_complejo(self):
        for texto, a, b in (("1/x", 0, 1), ("sqrt(x)", -1, 1),
                            ("exp(x)", 1000, 1001), ("(-1)^0.5", 0, 1)):
            with self.subTest(texto=texto), self.assertRaisesRegex(ValueError, "evaluar"):
                integral(TRAPECIO, parsear_funcion(texto), a, b)
        for valor in (math.inf, math.nan):
            with self.assertRaises(ValueError):
                integral(LEGENDRE, math.sin, 0, valor)

    def test_tablas_invalidas(self):
        for puntos in ([(0, 1)], [(0, 1), (0, 2)], [(0, 0), (2, 4), (1, 1)],
                       [(0, math.nan), (1, 2)], [(0, 1), (math.inf, 2)]):
            with self.subTest(puntos=puntos), self.assertRaises(ValueError):
                integral(TRAPECIO_COMPUESTO, puntos=puntos)
        with self.assertRaises(ValueError):
            integral(TRAPECIO, lambda x: x, 0, 1, puntos=[(0, 0), (1, 1)])

    def test_n_invalido(self):
        for metodo in (TRAPECIO_COMPUESTO, SIMPSON_COMPUESTO, GAUSS, LEGENDRE):
            for n in (0, -1, 2.5, True):
                with self.subTest(metodo=metodo.__name__, n=n), self.assertRaises(ValueError):
                    integral(metodo, math.sin, 0, 1, n=n)


class NewtonCotes(unittest.TestCase):
    def test_lineales_limites_invertidos_y_cero(self):
        def no_evaluar(x):
            self.fail("La integral de longitud cero no debe evaluar f.")

        for metodo in METODOS:
            with self.subTest(metodo=metodo.__name__):
                self.assertAlmostEqual(integral(metodo, lambda x: 3*x + 2, -2, 4), 30)
                self.assertAlmostEqual(integral(metodo, lambda x: 3*x + 2, 4, -2), -30)
                self.assertEqual(integral(metodo, no_evaluar, 0, 0), 0)

    def test_trapecios_con_pasos_desiguales(self):
        tabla = [(0, 0), (0.25, 0.0625), (1, 1)]
        esperado = 0.25 * 0.0625 / 2 + 0.75 * 1.0625 / 2
        self.assertAlmostEqual(integral(TRAPECIO_COMPUESTO, puntos=tabla), esperado)
        self.assertAlmostEqual(integral(TRAPECIO_COMPUESTO, puntos=tabla[::-1]), -esperado)

    def test_trapecio_compuesto_cuadratica(self):
        self.assertAlmostEqual(integral(TRAPECIO, lambda x: x*x, 0, 1), 0.5)
        # Para x², T_n = 1/3 + 1/(6*n²).
        for n in (1, 3, 20):
            self.assertAlmostEqual(integral(TRAPECIO_COMPUESTO, lambda x: x*x, 0, 1, n=n),
                                   1 / 3 + 1 / (6 * n*n))

    def test_simpson_exactitud_cubica(self):
        for grado in range(4):
            for metodo, kwargs in ((SIMPSON, {}), (SIMPSON_COMPUESTO, {"n": 8})):
                with self.subTest(grado=grado, metodo=metodo.__name__):
                    self.assertAlmostEqual(integral(metodo, lambda x: x**grado, 0, 2, **kwargs),
                                           2**(grado + 1) / (grado + 1))

    def test_simpson_desigual_es_opcional(self):
        tabla = [(0, 0), (0.1, 0.01), (1, 1)]
        with self.assertRaises(ValueError):
            integral(SIMPSON, puntos=tabla)
        for puntos, esperado in ((tabla, 1/3), (tabla[::-1], -1/3)):
            self.assertAlmostEqual(integral(SIMPSON, puntos=puntos, permitir_desiguales=True), esperado)
        xs = [0, 0.1, 1, 1.25, 3]
        self.assertAlmostEqual(integral(SIMPSON_COMPUESTO, puntos=[(x, x*x) for x in xs],
                                       permitir_desiguales=True), 9)

    def test_simpson_politicas_impares(self):
        with self.assertRaises(ValueError):
            integral(SIMPSON_COMPUESTO, lambda x: x*x, 0, 1, n=3)
        for n in (3, 5, 7):
            self.assertAlmostEqual(integral(SIMPSON_COMPUESTO, lambda x: x**3, 0, 1,
                                           n=n, politica_impar="3/8"), 0.25)
            self.assertAlmostEqual(integral(SIMPSON_COMPUESTO, lambda x: x**3, 1, 0,
                                           n=n, politica_impar="3/8"), -0.25)
        self.assertEqual(integral(SIMPSON_COMPUESTO, lambda x: x*x, 0, 1,
                                  n=1, politica_impar="trapecio"), 0.5)
        # Primeros dos intervalos por Simpson y último por trapecio.
        esperado = (2/3)**3 / 3 + (1/3) * ((2/3)**2 + 1) / 2
        self.assertAlmostEqual(integral(SIMPSON_COMPUESTO, lambda x: x*x, 0, 1,
                                       n=3, politica_impar="trapecio"), esperado)
        with self.assertRaises(ValueError):
            integral(SIMPSON_COMPUESTO, math.sin, 0, 1, n=1, politica_impar="3/8")
        with self.assertRaises(ValueError):
            integral(SIMPSON_COMPUESTO, puntos=[(0, 0), (0.1, 1), (0.3, 2), (1, 3)],
                     politica_impar="3/8", permitir_desiguales=True)

    def test_simpson_no_confunde_x_grandes_con_espaciado_uniforme(self):
        puntos = [(1e12, 0), (1e12 + 1, 1), (1e12 + 3, 9)]
        with self.assertRaises(ValueError):
            integral(SIMPSON, puntos=puntos)
        self.assertAlmostEqual(integral(SIMPSON, puntos=puntos, permitir_desiguales=True), 9)

    def test_exactitud_de_cardinalidad_simple(self):
        with self.assertRaises(ValueError):
            integral(TRAPECIO, puntos=[(0, 0), (1, 1), (2, 4)])
        with self.assertRaises(ValueError):
            integral(SIMPSON, puntos=[(0, 0), (1, 1)])


class Cuadraturas(unittest.TestCase):
    def test_momentos_gauss_legendre(self):
        for n in (1, 2, 3, 5, 10, 32):
            nodos, pesos = regla_legendre(n, False)
            self.assertAlmostEqual(math.fsum(pesos), 2, places=12)
            self.assertTrue(all(w > 0 for w in pesos))
            for grado in range(2*n):
                esperado = 0 if grado % 2 else 2 / (grado + 1)
                self.assertAlmostEqual(math.fsum(w * t**grado for t, w in zip(nodos, pesos)),
                                       esperado, places=12)

    def test_cambio_de_variable_y_paneles(self):
        for metodo in (GAUSS, LEGENDRE):
            self.assertAlmostEqual(integral(metodo, lambda x: x**5, 2, 4, n=3, paneles=3),
                                   (4**6 - 2**6) / 6, places=10)
            self.assertAlmostEqual(integral(metodo, math.sin, math.pi, 0, n=5, paneles=4), -2, places=11)

    def test_regla_manual_y_control_de_momentos(self):
        nodos = [-1/math.sqrt(3), 1/math.sqrt(3)]
        r = GAUSS(lambda x: x**3, 0, 2, nodos=nodos, pesos=[1, 1], mostrar_pasos=False)
        self.assertAlmostEqual(r["integral"], 4)
        self.assertTrue(all(m["error"] < 1e-14 for m in r["momentos"]))
        # No normalizar silenciosamente una regla incorrecta.
        r = GAUSS(lambda x: 1, -1, 1, nodos=[0], pesos=[3], mostrar_pasos=False)
        self.assertEqual(r["integral"], 3)
        self.assertEqual(r["momentos"][0]["error"], 1)

    def test_reglas_invalidas_y_newton_sin_convergencia(self):
        for nodos, pesos in (([], []), ([0, 0], [1, 1]), ([2], [2]), ([0], [1, 1]),
                              ([math.nan], [1]), ([0], [math.inf])):
            with self.subTest(nodos=nodos, pesos=pesos), self.assertRaises(ValueError):
                integral(GAUSS, math.sin, 0, 1, nodos=nodos, pesos=pesos)
        with self.assertRaises(ValueError):
            integral(GAUSS, math.sin, 0, 1, nodos=[0])
        with self.assertRaisesRegex(ValueError, "no convergió"):
            regla_legendre(5, False, max_iter=1)
        with self.assertRaises(ValueError):
            regla_legendre(2, False, tolerancia=0)
        with self.assertRaises(ValueError):
            aplicar_cuadratura(math.sin, 0, 1, [0], [2], paneles=0)


class RefinamientoYConsola(unittest.TestCase):
    def test_refinamiento_cumplido_y_agotado(self):
        calcular = lambda n: integral(TRAPECIO_COMPUESTO, lambda x: x*x, 0, 1, n=n)
        with contextlib.redirect_stdout(io.StringIO()):
            r = refinar_malla(calcular, 2, 1e-5, 8)
            agotado = refinar_malla(calcular, 2, 1e-15, 1)
        self.assertEqual(r["estado"], "criterio_cumplido")
        self.assertLess(abs(r["integral"] - 1/3), 1e-5)
        self.assertEqual(agotado["estado"], "max_refinamientos")

    def test_salida_contiene_sustitucion_y_aportes(self):
        for metodo in METODOS:
            salida = io.StringIO()
            with self.subTest(metodo=metodo.__name__), contextlib.redirect_stdout(salida):
                metodo(lambda x: x*x, 0, 1)
            self.assertIn("RESULTADO", salida.getvalue())
            self.assertIn("0", salida.getvalue())

    def ejecutar(self, archivo, entradas):
        proceso = subprocess.run([sys.executable, str(RAIZ / f"{archivo}.py")],
                                 input="\n".join(entradas) + "\n", text=True,
                                 capture_output=True, timeout=15, cwd=RAIZ)
        self.assertEqual(proceso.returncode, 0, proceso.stderr)
        self.assertNotIn("Traceback", proceso.stderr)
        self.assertNotIn("No se pudo completar", proceso.stdout)
        return proceso.stdout

    def test_seis_programas_interactivos(self):
        casos = [
            ("integracion-trapecio", ["1", "x^2", "0", "1", "", "1/3"], "0.5"),
            ("integracion-trapecio-compuesto", ["1", "x^2", "0", "1", "", "4", "n", "1/3"], "0.34375"),
            ("integracion-simpson-1-3", ["1", "x^3", "0", "1", "", "n", "1/4"], "0.25"),
            ("integracion-simpson-compuesto", ["1", "x^3", "0", "1", "", "n", "3/8", "5", "n", "1/4"], "0.25"),
            ("integracion-cuadratura-gauss", ["x^3", "0", "1", "", "1", "2", "1", "1/4"], "0.25"),
            ("integracion-gauss-legendre", ["x^3", "0", "1", "", "2", "1", "", "", "n", "1/4"], "0.25"),
        ]
        for archivo, entradas, esperado in casos:
            with self.subTest(archivo=archivo):
                salida = self.ejecutar(archivo, entradas)
                self.assertIn(f"RESULTADO: integral aproximada = {esperado}", salida)
                self.assertIn("Error absoluto", salida)

    def test_consola_tabla_desigual_cortes_y_refinamiento(self):
        salida = self.ejecutar("integracion-simpson-1-3", ["2", "0 0", "0.1 0.01", "1 1", "s", "1/3"])
        self.assertIn("Interpolación cuadrática", salida)
        salida = self.ejecutar("integracion-trapecio-compuesto",
                              ["1", "abs(x)", "-1", "1", "0", "2", "s", "0.001", "2", "1"])
        self.assertIn("INTEGRAL TOTAL APROXIMADA = 1", salida)
        self.assertIn("criterio de diferencia", salida)

    def test_fin_de_entrada(self):
        salida = self.ejecutar("integracion-gauss-legendre", [])
        self.assertIn("Programa finalizado", salida)

    def test_simpson_compuesto_entrada_en_codigo(self):
        modulo = cargar("integracion-simpson-compuesto")
        puntos = [(0.0, 0.0), (0.5, 0.125), (1.0, 1.0), (1.5, 3.375)]
        salida = io.StringIO()
        with (
            mock.patch.object(modulo, "USAR_ENTRADA_EN_CODIGO", True),
            mock.patch.object(modulo, "PUNTOS_EN_CODIGO", puntos),
            mock.patch.object(modulo, "POLITICA_IMPAR_EN_CODIGO", "3/8"),
            mock.patch.object(modulo, "REFERENCIA_EXACTA_EN_CODIGO", "81/64"),
            contextlib.redirect_stdout(salida),
        ):
            modulo.main()
        texto = salida.getvalue()
        self.assertIn("RESULTADO: integral aproximada = 1.265625", texto)
        self.assertIn("Error absoluto respecto de la referencia: 0", texto)

        salida_func = io.StringIO()
        with (
            mock.patch.object(modulo, "USAR_ENTRADA_EN_CODIGO", True),
            mock.patch.object(modulo, "PUNTOS_EN_CODIGO", []),
            mock.patch.object(modulo, "FUNCION_EN_CODIGO", "x^3"),
            mock.patch.object(modulo, "A_EN_CODIGO", 0),
            mock.patch.object(modulo, "B_EN_CODIGO", 2),
            mock.patch.object(modulo, "N_EN_CODIGO", 4),
            contextlib.redirect_stdout(salida_func),
        ):
            modulo.main()
        self.assertIn("RESULTADO: integral aproximada = 4", salida_func.getvalue())

        salida_error = io.StringIO()
        with (
            mock.patch.object(modulo, "USAR_ENTRADA_EN_CODIGO", True),
            mock.patch.object(modulo, "PUNTOS_EN_CODIGO", []),
            mock.patch.object(modulo, "FUNCION_EN_CODIGO", None),
            contextlib.redirect_stdout(salida_error),
        ):
            modulo.main()
        self.assertIn("No se pudo completar la integración", salida_error.getvalue())


if __name__ == "__main__":
    unittest.main()
