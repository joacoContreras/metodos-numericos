"""Euler explícito para y'=f(x,y), con condición inicial y(x0)=y0.

Ejecutar con python3 edo-euler.py.
"""

from edo_comun import EULER, Ecuacion, consola_edo_metodo, resolver_edo


def euler(f: Ecuacion, x0: float, y0: float, xf: float, **opciones) -> dict:
    return resolver_edo(f, x0, y0, xf, metodo=EULER, **opciones)


if __name__ == "__main__":
    consola_edo_metodo("MÉTODO DE EULER", "euler")
