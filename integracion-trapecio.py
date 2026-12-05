"""Regla del trapecio simple, con desarrollo completo en consola.

Ejecutar: python3 integracion-trapecio.py
Admite una función y límites (incluso invertidos o iguales) o dos puntos.
Desde Python: trapecio(lambda x: x**2, 0, 1, mostrar_pasos=False).
La aproximación integra la recta que une los extremos. Es exacta para grado 1.
Si |f''| <= M en [a,b], el error absoluto es <= M*|b-a|³/12.
"""

from __future__ import annotations

from integracion_comun import (
    Funcion, consola_newton_cotes, ejecutar_consola, preparar_datos,
    resultado_final, trapecios_tabla,
)


def trapecio(
    funcion: Funcion | None = None, a: float | None = None, b: float | None = None,
    *, puntos: list[tuple[float, float]] | None = None, mostrar_pasos: bool = True,
) -> dict:
    """T = (b-a)/2 * [f(a)+f(b)]. Una tabla debe contener exactamente 2 puntos."""
    tabla = preparar_datos(funcion, a, b, 1, puntos)
    if not tabla:
        if mostrar_pasos:
            print("a = b: la integral es cero; no se necesita evaluar f.")
        return resultado_final(0.0, mostrar_pasos)
    if len(tabla) != 2:
        raise ValueError("El trapecio simple requiere exactamente dos puntos; use el compuesto para más datos.")
    return trapecios_tabla(tabla, mostrar_pasos)


def main() -> None:
    ejecutar_consola("REGLA DEL TRAPECIO", lambda: consola_newton_cotes(trapecio, cantidad=2))


if __name__ == "__main__":
    main()
