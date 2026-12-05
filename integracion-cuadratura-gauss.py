"""Cuadratura de Gauss para integrales finitas con peso 1, paso a paso.

Ejecutar: python3 integracion-cuadratura-gauss.py
Permite usar Gauss-Legendre o ingresar una regla de nodos y pesos de [-1,1]
proporcionada por un enunciado. Las reglas manuales no se suponen gaussianas:
se muestra su control de momentos. Un nodo/peso redondeado afecta la exactitud.
No acepta directamente pesos de Hermite, Laguerre o Chebyshev: corresponden
a otra medida/dominio. Para otra regla se debe transformar primero la integral.

Gauss-Legendre es la cuadratura de Gauss para peso 1 en [-1,1]. Este archivo
enfatiza la aplicación/configuración de la regla; integracion-gauss-legendre.py
enfatiza además la construcción de raíces y pesos mediante Newton.
"""

from __future__ import annotations

import math

from integracion_comun import (
    Funcion, aplicar_cuadratura, ejecutar_consola, elegir, formato,
    integrar_por_tramos, leer_cortes, leer_entero, leer_funcion, leer_numero,
    limites, numero, regla_legendre,
)


def cuadratura_gauss(
    funcion: Funcion, a: float, b: float, n: int = 2, *,
    nodos: list[float] | None = None, pesos: list[float] | None = None,
    paneles: int = 1, mostrar_pasos: bool = True,
) -> dict:
    """I ≈ (b-a)/2 * suma(w_i*f((a+b)/2+(b-a)*t_i/2)).

    Sin regla manual usa n nodos de Gauss-Legendre. Con nodos/pesos se usa
    exactamente la regla ingresada, sin normalizarla ni atribuirle grado 2n-1.
    """
    manual = nodos is not None or pesos is not None
    if manual and (nodos is None or pesos is None):
        raise ValueError("Para una regla manual se necesitan tanto nodos como pesos.")
    if not manual:
        nodos, pesos = regla_legendre(n, mostrar_pasos=False)
        if mostrar_pasos:
            print(f"\nRegla Gauss-Legendre: {n} nodos; exactitud teórica hasta grado {2*n-1}.")
            print("La construcción de los nodos se desarrolla en integracion-gauss-legendre.py.")
    resultado = aplicar_cuadratura(funcion, a, b, nodos, pesos,
                                   paneles=paneles, mostrar_pasos=mostrar_pasos)
    if manual:
        # Momentos de peso 1: integral(t^k,-1,1) = 0 si k impar; 2/(k+1) si par.
        momentos = []
        if mostrar_pasos:
            print("\nCONTROL DE LA REGLA MANUAL EN [-1,1] (peso 1)")
            print("No demuestra que sea gaussiana; compara los primeros momentos.")
        for k in range(min(2 * len(nodos), 12)):
            teorico = 0.0 if k % 2 else 2 / (k + 1)
            calculado = math.fsum(numero(w) * numero(t)**k for t, w in zip(nodos, pesos))
            error = abs(calculado - teorico)
            momentos.append({"grado": k, "esperado": teorico, "calculado": calculado, "error": error})
            if mostrar_pasos:
                print(f"  k={k}: suma(w_i*t_i^{k})={formato(calculado)}; "
                      f"esperado={formato(teorico)}; diferencia={error:.3e}")
        resultado["momentos"] = momentos
    return resultado


def resolver_consola() -> float:
    funcion = leer_funcion()
    a, b = limites(leer_numero("Límite inicial a: "), leer_numero("Límite final b: "))
    bordes = [a, *leer_cortes(a, b), b]
    modo = elegir("Regla: 1=Gauss-Legendre, 2=nodos y pesos manuales [Enter=1]: ", ("1", "2"), "1")
    n = leer_entero("Cantidad de nodos por panel [Enter=2]: ", defecto=2)
    opciones = {}
    if modo == "2":
        print("Use nodos distintos en [-1,1] y pesos para peso 1 en ese intervalo.")
        nodos, pesos = [], []
        for i in range(n):
            nodos.append(leer_numero(f"t_{i}: "))
            pesos.append(leer_numero(f"w_{i}: "))
        opciones = {"nodos": nodos, "pesos": pesos}
    paneles = leer_entero("Paneles por tramo [Enter=1]: ", defecto=1)
    return integrar_por_tramos(lambda izq, der, mostrar: cuadratura_gauss(
        funcion, izq, der, n, paneles=paneles, mostrar_pasos=mostrar, **opciones), bordes)


def main() -> None:
    ejecutar_consola("INTEGRACIÓN POR CUADRATURA DE GAUSS", resolver_consola)


if __name__ == "__main__":
    main()
