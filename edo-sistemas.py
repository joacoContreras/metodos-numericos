"""Sistema de valor inicial con componentes y1, y2, ..., ym.

Ejecutar con python3 edo-sistemas.py.
Cada ecuación puede depender de x (o t) y de todas las componentes.
"""

from edo_comun import consola_edo, resolver_sistema


if __name__ == "__main__":
    consola_edo("SISTEMAS DE ECUACIONES DIFERENCIALES", sistema=True)
