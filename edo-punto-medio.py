"""Método explícito del punto medio para una ecuación de primer orden.

Ejecutar con python3 edo-punto-medio.py.
"""

from edo_comun import Ecuacion, PUNTO_MEDIO, consola_edo, resolver_edo


def punto_medio(f: Ecuacion, x0: float, y0: float, xf: float, **opciones) -> dict:
    return resolver_edo(f, x0, y0, xf, metodo=PUNTO_MEDIO, **opciones)


if __name__ == "__main__":
    consola_edo("MÉTODO DEL PUNTO MEDIO", "medio")
