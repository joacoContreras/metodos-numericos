"""Regla del trapecio compuesta, con todos los aportes y su suma.

Ejecutar: python3 integracion-trapecio-compuesto.py
Admite función con n>=1 subintervalos o tabla monótona de tamaño arbitrario.
La tabla puede tener pasos desiguales. Para funciones se pueden especificar
cortes interiores y refinamiento por duplicación de n con tolerancia absoluta.
Si la malla es uniforme y |f''|<=M, |error|<=M*|b-a|*h²/12.
Con pasos desiguales: |error|<=M*suma(|h_i|³)/12, bajo la misma suavidad.
"""

from __future__ import annotations

from integracion_comun import (
    Funcion, consola_newton_cotes, ejecutar_consola, entero, equiespaciados,
    formato, preparar_datos, resultado_final, trapecios_tabla,
)


def trapecio_compuesto(
    funcion: Funcion | None = None, a: float | None = None, b: float | None = None,
    n: int = 2, *, puntos: list[tuple[float, float]] | None = None,
    mostrar_pasos: bool = True,
) -> dict:
    """Suma trapecios. Con tabla, n se deduce de su cantidad de puntos."""
    entero(n, "n")
    tabla = preparar_datos(funcion, a, b, n, puntos)
    if not tabla:
        if mostrar_pasos:
            print("a = b: integral cero sin evaluar f.")
        return resultado_final(0.0, mostrar_pasos)
    if mostrar_pasos:
        print(f"\nSubintervalos: {len(tabla)-1}")
        if equiespaciados([x for x, _ in tabla]):
            h = (tabla[-1][0] - tabla[0][0]) / (len(tabla) - 1)
            print(f"Malla uniforme: h = (b-a)/n = {formato(h)}")
            print("Forma equivalente: T = h/2 * [y_0 + 2*(y_1+...+y_(n-1)) + y_n].")
        else:
            print("Malla desigual: se utiliza un h_i diferente en cada trapecio.")
    return trapecios_tabla(tabla, mostrar_pasos)


def main() -> None:
    ejecutar_consola("REGLA DEL TRAPECIO COMPUESTA",
                    lambda: consola_newton_cotes(trapecio_compuesto, compuesta=True))


if __name__ == "__main__":
    main()
