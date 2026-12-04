"""Spline lineal paso a paso a partir de una tabla de puntos (x, y).

Ejecución: python3 spline-lineal.py
Admite enteros, decimales (con punto o coma) y fracciones como 1/3.
Utiliza aritmética racional exacta y no requiere librerías externas.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


def parsear_numero(texto: str) -> Fraction:
    """Lee un número finito sin ejecutar expresiones ingresadas por el usuario."""
    try:
        return Fraction(texto.strip().replace(",", "."))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(
            "Ingrese un entero, decimal o fracción válida (ej.: -2, 1.5, 1/3)."
        ) from error


def formato(valor: Fraction) -> str:
    """Muestra enteros o fracciones sin redondear los cálculos."""
    return str(valor)


def diferencia(variable: str, valor: Fraction) -> str:
    """Escribe una resta con signos legibles, incluso para nodos negativos."""
    if valor < 0:
        return f"({variable} + {formato(-valor)})"
    return f"({variable} - {formato(valor)})"


@dataclass(frozen=True)
class Tramo:
    x0: Fraction
    y0: Fraction
    x1: Fraction
    y1: Fraction

    @property
    def pendiente(self) -> Fraction:
        return (self.y1 - self.y0) / (self.x1 - self.x0)

    @property
    def ordenada(self) -> Fraction:
        return self.y0 - self.pendiente * self.x0

    def evaluar(self, x: Fraction) -> Fraction:
        return self.y0 + self.pendiente * (x - self.x0)

    def ecuacion(self) -> str:
        """Devuelve la recta simplificada m*x + b."""
        m, b = self.pendiente, self.ordenada
        if m == 0:
            return formato(b)
        if m == 1:
            recta = "x"
        elif m == -1:
            recta = "-x"
        else:
            recta = f"({formato(m)})*x"
        if b > 0:
            recta += f" + {formato(b)}"
        elif b < 0:
            recta += f" - {formato(-b)}"
        return recta


def construir_spline(puntos: list[tuple[Fraction, Fraction]]) -> list[Tramo]:
    """Ordena la tabla y construye una recta por cada par de nodos vecinos."""
    if len(puntos) < 2:
        raise ValueError("Se necesitan al menos 2 puntos para construir el spline.")
    ordenados = sorted((Fraction(x), Fraction(y)) for x, y in puntos)
    tramos = []
    for (x0, y0), (x1, y1) in zip(ordenados, ordenados[1:]):
        if x0 == x1:
            raise ValueError(f"El valor x = {formato(x0)} está repetido.")
        tramos.append(Tramo(x0, y0, x1, y1))
    return tramos


def mostrar_construccion(tramos: list[Tramo]) -> None:
    """Explica las diferencias, pendientes y ecuaciones de todos los tramos."""
    print("\n1. TABLA ORDENADA POR x")
    print(" i | x | y")
    puntos = [(tramos[0].x0, tramos[0].y0)]
    puntos.extend((tramo.x1, tramo.y1) for tramo in tramos)
    for i, (x, y) in enumerate(puntos):
        print(f" {i} | {formato(x)} | {formato(y)}")

    print("\n2. CONSTRUCCIÓN DE LOS TRAMOS")
    print("Entre dos nodos consecutivos se usa una recta:")
    print("  m_i = (y_(i+1) - y_i) / (x_(i+1) - x_i)")
    print("  S_i(x) = y_i + m_i*(x - x_i) = m_i*x + b_i")
    for i, t in enumerate(tramos):
        dx, dy = t.x1 - t.x0, t.y1 - t.y0
        print(f"\nTramo {i}: [{formato(t.x0)}, {formato(t.x1)}]")
        print(f"  Puntos: ({t.x0}, {t.y0}) y ({t.x1}, {t.y1})")
        print(f"  Δx = ({t.x1}) - ({t.x0}) = {dx}")
        print(f"  Δy = ({t.y1}) - ({t.y0}) = {dy}")
        print(f"  m_{i} = ({dy}) / ({dx}) = {t.pendiente}")
        print(f"  S_{i}(x) = ({t.y0}) + ({t.pendiente})*{diferencia('x', t.x0)}")
        print(f"  b_{i} = ({t.y0}) - ({t.pendiente})*({t.x0}) = {t.ordenada}")
        print(f"  S_{i}(x) = {t.ecuacion()}")
        print(
            f"  Verificación: S_{i}({t.x0}) = {t.evaluar(t.x0)}; "
            f"S_{i}({t.x1}) = {t.evaluar(t.x1)}"
        )

    print("\n3. FUNCIÓN SPLINE LINEAL POR INTERVALOS")
    for i, t in enumerate(tramos):
        signo = "<=" if i == len(tramos) - 1 else "<"
        print(f"  S(x) = {t.ecuacion()}    si {t.x0} <= x {signo} {t.x1}")
    print(f"\nDominio: [{tramos[0].x0}, {tramos[-1].x1}].")
    print("Los tramos coinciden en los nodos compartidos: el spline es continuo.")
    print("Las pendientes pueden cambiar de un tramo al siguiente.")


def evaluar_spline(tramos: list[Tramo], x: Fraction) -> tuple[int, Fraction]:
    """Selecciona el intervalo de x; no extrapola fuera de la tabla."""
    if not tramos:
        raise ValueError("Primero debe construir un spline con al menos 2 puntos.")
    for i, tramo in enumerate(tramos):
        if tramo.x0 <= x < tramo.x1 or (i == len(tramos) - 1 and x == tramo.x1):
            return i, tramo.evaluar(x)
    raise ValueError(
        f"x = {formato(x)} está fuera del dominio "
        f"[{tramos[0].x0}, {tramos[-1].x1}]. No se realiza extrapolación."
    )


def mostrar_evaluacion(tramos: list[Tramo], x: Fraction) -> None:
    """Muestra la selección del tramo, la sustitución y el resultado exacto."""
    i, resultado = evaluar_spline(tramos, x)
    t = tramos[i]
    desplazamiento = x - t.x0
    aporte = t.pendiente * desplazamiento
    print(f"\nEvaluación de S({x}):")
    print(f"  1) Se usa el tramo {i}, entre {t.x0} y {t.x1}.")
    print(f"     S_{i}(x) = {t.ecuacion()}")
    print(f"  2) S({x}) = ({t.y0}) + ({t.pendiente})*{diferencia(f'({x})', t.x0)}")
    print(f"  3) x - x_{i} = ({x}) - ({t.x0}) = {desplazamiento}")
    print(f"  4) m_{i}*(x - x_{i}) = ({t.pendiente})*({desplazamiento}) = {aporte}")
    print(f"  5) S({x}) = ({t.y0}) + ({aporte}) = {resultado}")
    if resultado.denominator != 1:
        try:
            aproximacion = f"{float(resultado):.12g}"
        except OverflowError:
            return  # El resultado exacto ya se mostró aunque exceda el rango float.
        print(f"     Aproximación decimal: {aproximacion}")


def leer_puntos() -> list[tuple[Fraction, Fraction]]:
    while True:
        try:
            cantidad = int(input("Cantidad de puntos (n >= 2): "))
            if cantidad < 2:
                raise ValueError
            break
        except ValueError:
            print("Error: ingrese un número entero mayor o igual a 2.")

    print("\nIngrese cada fila como 'x y' o 'x; y'.")
    print("Ejemplos: 1 2 | 1/2 3.5 | 1,5; 2,75")
    puntos: list[tuple[Fraction, Fraction]] = []
    abscisas: set[Fraction] = set()
    for i in range(cantidad):
        while True:
            entrada = input(f"Punto {i + 1} (x y): ").strip()
            partes = entrada.split(";") if ";" in entrada else entrada.split()
            try:
                if len(partes) != 2:
                    raise ValueError("Ingrese exactamente dos valores: x e y.")
                x, y = (parsear_numero(parte) for parte in partes)
                if x in abscisas:
                    raise ValueError(f"x = {x} ya fue ingresado. Las x deben ser distintas.")
                puntos.append((x, y))
                abscisas.add(x)
                break
            except ValueError as error:
                print(f"Error: {error}")
    return puntos


def menu_evaluacion(tramos: list[Tramo]) -> None:
    print("\n4. EVALUACIÓN DEL SPLINE")
    while True:
        opcion = input("\n¿Desea evaluar un valor de x? [s/n]: ").strip().lower()
        if opcion in {"n", "no", "salir", ""}:
            return
        if opcion not in {"s", "si", "sí"}:
            print("Responda 's' o 'n'.")
            continue
        while True:
            try:
                x = parsear_numero(input("Valor de x a evaluar: "))
                mostrar_evaluacion(tramos, x)
                break
            except ValueError as error:
                print(f"Error: {error}")
                print("Intente con otro valor de x.")


def main() -> None:
    print("=== INTERPOLACIÓN MEDIANTE SPLINE LINEAL ===")
    try:
        tramos = construir_spline(leer_puntos())
        mostrar_construccion(tramos)
        menu_evaluacion(tramos)
    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")


if __name__ == "__main__":
    main()
