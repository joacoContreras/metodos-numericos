"""Runge–Kutta de cuarto orden con fórmulas clásica y de tres octavos.

Ejecutar con python3 edo-rk4.py.
"""

from edo_comun import Ecuacion, consola_edo_metodo, metodo_rk4, resolver_edo


def rk4(f: Ecuacion, x0: float, y0: float, xf: float, *, variante: str = "clasico", **opciones) -> dict:
    return resolver_edo(f, x0, y0, xf, metodo=metodo_rk4(variante), **opciones)


if __name__ == "__main__":
    consola_edo_metodo("RUNGE–KUTTA DE CUARTO ORDEN", "rk4")
