"""Derivación con el punto actual y nodos anteriores en una malla uniforme.

Ejecutar con python3 diferenciacion-hacia-atras.py.
"""

from diferenciacion_comun import consola_diferenciacion, diferenciar


def diferencias_hacia_atras(funcion=None, x=None, h=None, **opciones) -> dict:
    return diferenciar(funcion, x, h, direccion="atras", **opciones)


if __name__ == "__main__":
    consola_diferenciacion("DIFERENCIAS FINITAS HACIA ATRÁS", direccion="atras")
