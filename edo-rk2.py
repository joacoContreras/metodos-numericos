"""Familia Runge–Kutta de orden dos, con Heun, punto medio y Ralston.

Ejecutar con python3 edo-rk2.py.
"""

from edo_comun import Ecuacion, consola_edo, metodo_rk2, resolver_edo


def rk2(f: Ecuacion, x0: float, y0: float, xf: float, *, c2: float = 1.0, **opciones) -> dict:
    return resolver_edo(f, x0, y0, xf, metodo=metodo_rk2(c2), **opciones)


if __name__ == "__main__":
    consola_edo("RUNGE–KUTTA DE SEGUNDO ORDEN", "rk2")
