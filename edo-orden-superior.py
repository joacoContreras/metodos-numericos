"""EDO de orden superior reducida a un sistema de primer orden.

Ejecutar con python3 edo-orden-superior.py.
Para y'' = -y, ingrese orden 2, la expresión -y y los datos iniciales de y y dy.
Para órdenes mayores, d2y, d3y, ... representan las derivadas sucesivas.
"""

from edo_comun import consola_edo, resolver_orden_superior


if __name__ == "__main__":
    consola_edo("ECUACIONES DIFERENCIALES DE ORDEN SUPERIOR", superior=True)
