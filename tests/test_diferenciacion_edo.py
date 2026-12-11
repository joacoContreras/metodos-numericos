"""Pruebas de fórmulas, etapas acopladas y entradas de consola."""

from __future__ import annotations

import math
import subprocess
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from diferenciacion_comun import diferenciar, esquema_derivada, operador_diferencias
from edo_comun import (
    EULER, PUNTO_MEDIO, metodo_heun, metodo_rk2, metodo_rk4, resolver_edo,
    resolver_orden_superior, resolver_sistema,
)


class DiferenciasFinitas(unittest.TestCase):
    def test_momentos_de_los_pesos_y_orden_de_precision(self):
        for direccion in ("adelante", "atras", "centrado"):
            for orden in range(1, 6):
                for precision in (2, 4, 6):
                    with self.subTest(direccion=direccion, orden=orden, precision=precision):
                        esquema = esquema_derivada(direccion, orden, precision)
                        for grado in range(orden + precision):
                            momento = sum(w * d**grado for d, w in esquema.coeficientes)
                            self.assertEqual(momento, math.factorial(orden) if grado == orden else 0)
                        self.assertNotEqual(sum(w * d**(orden + precision) for d, w in esquema.coeficientes), 0)

    def test_operadores_iterados_y_normalizacion(self):
        for direccion, numerador in (("adelante", 2.25), ("atras", 0.75), ("centrado", 1.5)):
            with self.subTest(direccion=direccion):
                r = operador_diferencias(lambda x: x**3, 1, 0.5, direccion=direccion,
                                         orden=2, mostrar_pasos=False)
                self.assertAlmostEqual(r["operador"], numerador)
                self.assertAlmostEqual(r["derivada"], numerador / 0.5**2)

    def test_tabla_centrada_con_o_sin_nodo_de_peso_cero(self):
        for puntos in ([(2, 8), (0, 0)], [(0, 0), (1, 1), (2, 8)]):
            r = diferenciar(puntos=puntos, exacta=lambda x: 3*x**2, mostrar_pasos=False)
            self.assertEqual((r["x"], r["h"], r["derivada"]), (1, 1, 4))
            self.assertEqual(r["error_verdadero"], -1)
            self.assertEqual(r["error_exacto"], 1)
            self.assertAlmostEqual(r["error_porcentual"], 100 / 3)
        with self.assertRaisesRegex(ValueError, "separaciones"):
            diferenciar(puntos=[(0, 0), (1, 1), (3, 9)], mostrar_pasos=False)

    def test_error_estimado_y_porcentaje_indefinido(self):
        r = diferenciar(math.sin, 0, 0.2, precision=4, exacta=1, comparar_pasos=True, mostrar_pasos=False)
        self.assertAlmostEqual(r["error_estimado"] / r["error_exacto"], 1, places=3)
        r = diferenciar(lambda x: 25, 0, 0.1, orden=4, precision=4, exacta=0, mostrar_pasos=False)
        self.assertEqual(r["derivada"], 0)
        self.assertEqual(r["error_exacto"], 0)
        self.assertIsNone(r["error_porcentual"])

    def test_dominio_y_paso_del_esquema(self):
        with self.assertRaisesRegex(ValueError, "evaluar f"):
            diferenciar(math.sqrt, 0, 0.1, mostrar_pasos=False)
        with self.assertRaisesRegex(ValueError, "pierde precisión"):
            diferenciar(math.sin, 1e15, 1e-6, mostrar_pasos=False)


class EcuacionesDiferenciales(unittest.TestCase):
    def test_etapas_de_euler_heun_y_punto_medio(self):
        casos = ((EULER, 1.2), (metodo_heun(), 1.224), (PUNTO_MEDIO, 1.222),
                 (metodo_heun(2), 1.2264))
        for metodo, esperado in casos:
            with self.subTest(metodo=metodo):
                r = resolver_edo(lambda x, y: x*x + y, 0, 1, 0.2, n=1, metodo=metodo, mostrar_pasos=False)
                self.assertAlmostEqual(r["y"], esperado)

    def test_rk2_y_rk4_reducen_error_segun_su_orden(self):
        casos = [(metodo_rk2(c2), 3.5) for c2 in (0.5, 2 / 3, 1, 0.75)]
        casos += [(metodo_rk4(variante), 14) for variante in ("clasico", "3/8")]
        for metodo, razon_minima in casos:
            with self.subTest(metodo=metodo.nombre):
                errores = [resolver_edo(lambda x, y: (1+x)*y, 0, 1, 1, n=n, metodo=metodo,
                                        exacta=lambda x: math.exp(x + x*x/2), mostrar_pasos=False)["error_exacto"]
                           for n in (16, 32)]
                self.assertGreater(errores[0] / errores[1], razon_minima)

    def test_malla_invertida_y_ultimo_paso(self):
        r = resolver_edo(lambda x, y: 1, 1, 1, 0, h=0.3, metodo=EULER, mostrar_pasos=False)
        self.assertEqual(r["pasos"], 4)
        self.assertEqual(r["x"], 0)
        self.assertAlmostEqual(r["historial"][-1]["h"], -0.1)
        self.assertAlmostEqual(r["y"], 0)
        r = resolver_edo(lambda x, y: 1, 2, 0, 2.2, h=0.1, mostrar_pasos=False)
        self.assertEqual(r["pasos"], 2)
        self.assertEqual(r["x"], 2.2)

    def test_intervalo_nulo_e_ingresos_invalidos(self):
        def no_evaluar(x, y):
            self.fail("Con intervalo nulo no hay pendientes que evaluar.")

        r = resolver_edo(no_evaluar, 2, -1, 2, n=4, exacta=0, mostrar_pasos=False)
        self.assertEqual((r["pasos"], r["y"], r["error_exacto"]), (0, -1, 1))
        self.assertIsNone(r["error_porcentual"])
        with self.assertRaises(ValueError):
            resolver_edo(no_evaluar, 0, 1, 1, n=2, h=0.5, mostrar_pasos=False)
        for c2 in (0, 1e-30):
            with self.subTest(c2=c2), self.assertRaises(ValueError):
                metodo_rk2(c2)

    def test_sistema_usa_el_mismo_vector_para_cada_etapa(self):
        ecuaciones = (lambda x, y1, y2: y2, lambda x, y1, y2: -y1)
        r = resolver_sistema(ecuaciones, 0, (1, 1), 0.2, n=1, metodo=EULER, mostrar_pasos=False)
        self.assertEqual(r["y"], (1.2, 0.8))
        r = resolver_sistema(ecuaciones, 0, (1, 0), 1, n=32, mostrar_pasos=False)
        self.assertAlmostEqual(r["y"][0], math.cos(1), places=7)
        self.assertAlmostEqual(r["y"][1], -math.sin(1), places=7)

    def test_reduccion_de_tercer_orden_y_referencias_por_componente(self):
        r = resolver_orden_superior(lambda x, y, dy, d2y: 6, 0, (0, 0, 0), 1, n=4,
                                    referencias=(1, lambda x: 3*x**2, None), mostrar_pasos=False)
        self.assertEqual(r["y"], (1, 3, 6))
        self.assertIsNone(r["historial"][0]["errores"][0]["exacto"])
        self.assertEqual(r["historial"][1]["errores"][1]["exacto"], 3 / 16)
        self.assertEqual(r["errores"][0]["error_porcentual"], 0)
        self.assertIsNone(r["errores"][2]["error_exacto"])


class Consolas(unittest.TestCase):
    def test_programas_interactivos(self):
        escalar = ["y", "0", "1", "0.2", "1", "1"]
        sistema = ["2", "y2", "-y1", "0", "1", "0", "0.2", "1", "1", "1", "-1", "2", "cos(t)", "-sin(t)"]
        superior = ["2", "-y", "0", "1", "0", "0.2", "1", "1", "1", "-1", "1", "0", ""]
        casos = [
            ("diferenciacion-operadores", ["1", "2", "1", "x^2", "1", "1/2", "n", "2"], "Δ_h^2"),
            ("diferenciacion-hacia-atras", ["1", "2", "2", "0 0", "1 1", "2 4", "4"], "f^(1)(2) ≈ 4"),
            ("diferenciacion-centrada", ["1", "2", "2", "n", "-1 -1", "1 1", "1"], "f^(1)(0) ≈ 1"),
            ("diferenciacion-orden-superior", ["3", "2", "4", "1", "x^4", "1/2", "1/4", "n", "3"], "f^(2)(0.5) ≈ 3"),
            ("edo-euler", ["1", *escalar, "-1", "2", "exp(t)"], "y ≈ 1.2"),
            ("edo-euler", ["2", "x^2", "2*x", "0", "1", "1", "2", "0"], "y ≈ 0.5"),
            ("edo-heun", [*escalar, "2", "-1", "1", "1.2"], "Corrección 2"),
            ("edo-punto-medio", [*escalar, "-1", "2", "exp(x)"], "y ≈ 1.22"),
            ("edo-rk2", [*escalar, "3", "-1", "2", "exp(x)"], "RK2 (Ralston)"),
            ("edo-rk4", ["1", *escalar, "2", "-1", "2", "exp(x)"], "k4 = F("),
            ("edo-rk4", ["2", "exp(x)", "exp(x)", "0", "1", "1", "4", "1", "0"],
             "y ≈ 2.7182841547"),
            ("edo-sistemas", sistema, "y2 ≈ -0.2"),
            ("edo-orden-superior", superior, "d(y)/dx = dy"),
        ]
        for archivo, entradas, resultado in casos:
            with self.subTest(archivo=archivo):
                proceso = subprocess.run([sys.executable, str(RAIZ / f"{archivo}.py")],
                                         input="\n".join(entradas) + "\n", text=True,
                                         capture_output=True, cwd=RAIZ, timeout=15)
                self.assertEqual(proceso.returncode, 0, proceso.stderr)
                self.assertNotIn("No se pudo completar", proceso.stdout)
                self.assertIn("RESULTADO", proceso.stdout)
                self.assertIn("Error exacto (absoluto)", proceso.stdout)
                self.assertIn(resultado, proceso.stdout)


if __name__ == "__main__":
    unittest.main()
