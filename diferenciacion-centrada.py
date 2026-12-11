"""Derivación con nodos simétricos y precisión de orden par.

Ejecutar con python3 diferenciacion-centrada.py.
"""

from diferenciacion_comun import consola_diferenciacion, diferenciar


def diferencias_centradas(funcion=None, x=None, h=None, **opciones) -> dict:
    return diferenciar(funcion, x, h, direccion="centrado", **opciones)


if __name__ == "__main__":
    consola_diferenciacion("DIFERENCIAS FINITAS CENTRADAS", direccion="centrado")
