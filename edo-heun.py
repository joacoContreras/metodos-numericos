"""Heun con predictor de Euler y una o varias correcciones trapezoidales.

Ejecutar con python3 edo-heun.py.
"""

from edo_comun import Ecuacion, consola_edo, metodo_heun, resolver_edo


def heun(f: Ecuacion, x0: float, y0: float, xf: float, *, correcciones: int = 1, **opciones) -> dict:
    return resolver_edo(f, x0, y0, xf, metodo=metodo_heun(correcciones), **opciones)


if __name__ == "__main__":
    consola_edo("MÉTODO DE HEUN", "heun")
