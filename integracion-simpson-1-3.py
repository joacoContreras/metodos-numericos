"""Simpson 1/3 simple: dos subintervalos, tres evaluaciones.

Ejecutar: python3 integracion-simpson-1-3.py
Por defecto se exige que el nodo interior sea el punto medio.
Con permitir_desiguales=True se integra el interpolante de Lagrange cuadrático
para tres nodos desiguales: es otra regla, exacta hasta grado 2 en general.
Con pasos iguales, Simpson es exacto hasta grado 3 y, si |f''''|<=M,
el error está acotado por M*|b-a|⁵/2880.
"""

from __future__ import annotations

from integracion_comun import (
    Funcion, consola_newton_cotes, ejecutar_consola, mostrar_tabla,
    panel_simpson, preparar_datos, resultado_final,
)


def simpson_1_3(
    funcion: Funcion | None = None, a: float | None = None, b: float | None = None,
    *, puntos: list[tuple[float, float]] | None = None,
    permitir_desiguales: bool = False, mostrar_pasos: bool = True,
) -> dict:
    """S = h/3 * [f(a)+4*f((a+b)/2)+f(b)], h=(b-a)/2."""
    tabla = preparar_datos(funcion, a, b, 2, puntos)
    if not tabla:
        if mostrar_pasos:
            print("a = b: integral cero sin evaluar f.")
        return resultado_final(0.0, mostrar_pasos)
    if len(tabla) != 3:
        raise ValueError("Simpson 1/3 simple requiere exactamente tres puntos.")
    mostrar_tabla(tabla, mostrar_pasos)
    if mostrar_pasos:
        print("\n2. INTEGRACIÓN DEL POLINOMIO CUADRÁTICO QUE PASA POR LOS TRES NODOS")
    panel = panel_simpson(tabla, 0, mostrar_pasos, permitir_desiguales)
    return resultado_final(panel["integral"], mostrar_pasos, tabla=tabla, tramos=[panel])


def main() -> None:
    ejecutar_consola("REGLA DE SIMPSON 1/3",
                    lambda: consola_newton_cotes(simpson_1_3, cantidad=3, simpson=True))


if __name__ == "__main__":
    main()
