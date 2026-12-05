"""Gauss-Legendre: construye y aplica una regla de n nodos, sin tablas fijas.

Ejecutar: python3 integracion-gauss-legendre.py
Muestra recurrencia de Legendre, semillas, todas las iteraciones de Newton,
pesos, cambio de variable, tabla de evaluaciones y suma de cada panel.
Permite n>=1, límites invertidos/iguales, cortes interiores, paneles y tolerancias
configurables. El refinamiento opcional duplica paneles manteniendo n fijo.
Integra polinomios de grado <= 2*n-1 exactamente en aritmética exacta.
Aunque los nodos no incluyen extremos, eso no certifica convergencia de una
integral impropia. Los límites infinitos requieren transformar la integral.
"""

from __future__ import annotations

from integracion_comun import (
    Funcion, aplicar_cuadratura, ejecutar_consola, elegir, integrar_por_tramos,
    leer_cortes, leer_entero, leer_funcion, leer_numero, limites, refinar_malla,
    regla_legendre,
)


def gauss_legendre(
    funcion: Funcion, a: float, b: float, n: int = 2, *, paneles: int = 1,
    tolerancia_newton: float = 1e-14, max_iter_newton: int = 100,
    mostrar_pasos: bool = True,
) -> dict:
    """Calcula n raíces de P_n y pesos 2/[(1-t²)*P'_n(t)²]; aplica la regla."""
    nodos, pesos = regla_legendre(n, mostrar_pasos, tolerancia=tolerancia_newton,
                                  max_iter=max_iter_newton)
    return aplicar_cuadratura(funcion, a, b, nodos, pesos,
                             paneles=paneles, mostrar_pasos=mostrar_pasos)


def resolver_consola() -> float:
    funcion = leer_funcion()
    a, b = limites(leer_numero("Límite inicial a: "), leer_numero("Límite final b: "))
    bordes = [a, *leer_cortes(a, b), b]
    n = leer_entero("Nodos por panel n [Enter=2]: ", defecto=2)
    paneles = leer_entero("Paneles por tramo [Enter=1]: ", defecto=1)
    tolerancia = leer_numero("Tolerancia de Newton para los nodos [Enter=1e-14]: ", 1e-14)
    max_iter = leer_entero("Máximo de iteraciones de Newton [Enter=100]: ", defecto=100)
    nodos, pesos = regla_legendre(n, tolerancia=tolerancia, max_iter=max_iter)

    def calcular(cantidad: int, mostrar: bool) -> float:
        return integrar_por_tramos(lambda izq, der, pasos: aplicar_cuadratura(
            funcion, izq, der, nodos, pesos, paneles=cantidad, mostrar_pasos=pasos), bordes, mostrar)

    valor = calcular(paneles, True)
    if elegir("¿Refinar duplicando paneles? [s/n, Enter=n]: ", ("s", "n"), "n") == "s":
        tol = leer_numero("Tolerancia absoluta para la integral [Enter=0.000001]: ", 1e-6)
        maximo = leer_entero("Máximo de refinamientos [Enter=8]: ", defecto=8)
        refinado = refinar_malla(lambda k: calcular(k, False), paneles, tol, maximo)
        print("\nDESARROLLO CON LA MALLA FINAL")
        valor = calcular(refinado["n"], True)
    return valor


def main() -> None:
    ejecutar_consola("INTEGRACIÓN POR GAUSS-LEGENDRE", resolver_consola)


if __name__ == "__main__":
    main()
