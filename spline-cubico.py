"""Spline cúbico con condiciones de borde configurables, resuelto por Gauss.

Ejecución: python3 spline-cubico.py
Entrada: tabla de puntos (x, y), con enteros, decimales o fracciones.
Cada tramo tiene la forma S_i(x) = a_i*x^3 + b_i*x^2 + c_i*x + d_i.
Se exige interpolación y continuidad de la primera y segunda derivadas.
El sistema se cierra fijando la primera o segunda derivada en cada extremo.
Por defecto se usan condiciones naturales: S''(x_inicial) = S''(x_final) = 0.
Con dos puntos y condiciones naturales se obtiene la recta que los une.
Muestra el armado del sistema, las operaciones de Gauss, el conjunto
solución, las verificaciones y la evaluación interactiva paso a paso.
No requiere librerías externas y utiliza aritmética racional exacta.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


def parsear_numero(texto: str) -> Fraction:
    """Acepta enteros, decimales con punto/coma y fracciones, sin usar eval."""
    try:
        return Fraction(texto.strip().replace(",", "."))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(
            "Ingrese un entero, decimal o fracción válida (ej.: -2, 1.5, 1/3)."
        ) from error


def aproximacion_decimal(valor: Fraction) -> str:
    try:
        return f"{float(valor):.12g}"
    except OverflowError:
        return "fuera del rango decimal; consulte el valor exacto"


def formatear_expresion(coeficientes: list[Fraction], nombres: list[str]) -> str:
    """Combina términos sin ceros ni signos redundantes."""
    partes = []
    for coef, nombre in zip(coeficientes, nombres):
        if coef == 0:
            continue
        magnitud = abs(coef)
        if not nombre:
            termino = str(magnitud)
        elif magnitud == 1:
            termino = nombre
        else:
            termino = f"({magnitud})*{nombre}"
        if not partes:
            partes.append(f"-{termino}" if coef < 0 else termino)
        else:
            partes.append(f"{'-' if coef < 0 else '+'} {termino}")
    return " ".join(partes) or "0"


def formatear_matriz(matriz: list[list[Fraction]]) -> str:
    """Alinea la matriz ampliada [A | d] sin redondear sus entradas."""
    textos = [[str(valor) for valor in fila] for fila in matriz]
    anchos = [max(len(fila[j]) for fila in textos) for j in range(len(textos[0]))]
    lineas = []
    for i, fila in enumerate(textos):
        izquierda = "  ".join(valor.rjust(anchos[j]) for j, valor in enumerate(fila[:-1]))
        lineas.append(f"F{i + 1}: [ {izquierda} | {fila[-1].rjust(anchos[-1])} ]")
    return "\n".join(lineas)


@dataclass(frozen=True)
class Tramo:
    x0: Fraction
    x1: Fraction
    a: Fraction
    b: Fraction
    c: Fraction
    d: Fraction

    def evaluar(self, x: Fraction) -> Fraction:
        return ((self.a * x + self.b) * x + self.c) * x + self.d

    def derivada(self, x: Fraction) -> Fraction:
        return (3 * self.a * x + 2 * self.b) * x + self.c

    def segunda_derivada(self, x: Fraction) -> Fraction:
        return 6 * self.a * x + 2 * self.b

    def ecuacion(self) -> str:
        return formatear_expresion([self.a, self.b, self.c, self.d], ["x^3", "x^2", "x", ""])


def construir_sistema(
    puntos: list[tuple[Fraction, Fraction]],
    condicion_inicial: tuple[int, Fraction] = (2, Fraction(0)),
    condicion_final: tuple[int, Fraction] = (2, Fraction(0)),
) -> dict:
    """Arma las 4m ecuaciones para m tramos: a_0,b_0,c_0,d_0,...

    Cada condición es (orden de derivada, valor), con orden 1 o 2.
    Por ejemplo, (2, Fraction(1)) impone segunda derivada igual a 1.
    Las condiciones se aplican a la menor y mayor x, respectivamente.
    """
    if len(puntos) < 2:
        raise ValueError("Se necesitan al menos 2 puntos para construir el spline.")
    ordenados = sorted((Fraction(x), Fraction(y)) for x, y in puntos)
    if any(izq[0] == der[0] for izq, der in zip(ordenados, ordenados[1:])):
        raise ValueError("Las x deben ser distintas: hay abscisas repetidas.")

    m = len(ordenados) - 1
    n = 4 * m
    variables = [f"{letra}_{i}" for i in range(m) for letra in "abcd"]
    matriz: list[list[Fraction]] = []
    condiciones: list[str] = []

    # Dos ecuaciones por tramo: cada polinomio pasa por sus dos extremos.
    for i in range(m):
        for x, y in ordenados[i:i + 2]:
            fila = [Fraction(0)] * (n + 1)
            fila[4 * i:4 * i + 4] = [x**3, x**2, x, Fraction(1)]
            fila[-1] = y
            matriz.append(fila)
            condiciones.append(
                f"Interpolación: S_{i}({x}) = {y}; "
                f"a_{i}*({x})^3 + b_{i}*({x})^2 + c_{i}*({x}) + d_{i} = {y}"
            )

    # m-1 ecuaciones para la continuidad de la primera derivada.
    for i in range(1, m):
        x = ordenados[i][0]
        fila = [Fraction(0)] * (n + 1)
        fila[4 * (i - 1):4 * (i - 1) + 3] = [3 * x**2, 2 * x, Fraction(1)]
        fila[4 * i:4 * i + 3] = [-3 * x**2, -2 * x, Fraction(-1)]
        matriz.append(fila)
        condiciones.append(
            f"Continuidad de S': S_{i - 1}'({x}) = S_{i}'({x}); "
            f"3*a_{i - 1}*({x})^2 + 2*b_{i - 1}*({x}) + c_{i - 1} = "
            f"3*a_{i}*({x})^2 + 2*b_{i}*({x}) + c_{i}"
        )

    # m-1 ecuaciones para la continuidad de la segunda derivada.
    for i in range(1, m):
        x = ordenados[i][0]
        fila = [Fraction(0)] * (n + 1)
        fila[4 * (i - 1):4 * (i - 1) + 2] = [6 * x, Fraction(2)]
        fila[4 * i:4 * i + 2] = [-6 * x, Fraction(-2)]
        matriz.append(fila)
        condiciones.append(
            f"Continuidad de S'': S_{i - 1}''({x}) = S_{i}''({x}); "
            f"6*a_{i - 1}*({x}) + 2*b_{i - 1} = 6*a_{i}*({x}) + 2*b_{i}"
        )

    # Una condición de primera o segunda derivada en cada extremo.
    bordes = []
    for i, x, (orden, valor) in [
        (0, ordenados[0][0], condicion_inicial),
        (m - 1, ordenados[-1][0], condicion_final),
    ]:
        if orden not in (1, 2):
            raise ValueError("El orden de la derivada de borde debe ser 1 o 2.")
        valor = Fraction(valor)
        coeficientes = (
            [3 * x**2, 2 * x, Fraction(1), Fraction(0)]
            if orden == 1 else [6 * x, Fraction(2), Fraction(0), Fraction(0)]
        )
        fila = [Fraction(0)] * (n + 1)
        fila[4 * i:4 * i + 4] = coeficientes
        fila[-1] = valor
        matriz.append(fila)
        primas = "'" * orden
        condiciones.append(
            f"Condición de borde: S_{i}{primas}({x}) = {valor}; "
            f"{formatear_expresion(coeficientes, variables[4 * i:4 * i + 4])} = {valor}"
        )
        bordes.append((i, x, orden, valor))
    return {
        "puntos": ordenados,
        "variables": variables,
        "matriz": matriz,
        "condiciones": condiciones,
        "bordes": bordes,
    }


def mostrar_sistema(sistema: dict) -> None:
    puntos = sistema["puntos"]
    m = len(puntos) - 1
    print("\n1. TABLA ORDENADA POR x")
    print(" i | x | y")
    for i, (x, y) in enumerate(puntos):
        print(f" {i} | {x} | {y}")

    print("\n2. PLANTEO DEL SPLINE CÚBICO")
    for i in range(m):
        print(
            f"  S_{i}(x) = a_{i}*x^3 + b_{i}*x^2 + c_{i}*x + d_{i}, "
            f"entre {puntos[i][0]} y {puntos[i + 1][0]}"
        )
    print(f"\nHay {m} tramos y 4*{m} = {4 * m} incógnitas.")
    print(f"  Interpolación en ambos extremos: 2*{m} = {2 * m} ecuaciones.")
    print(f"  Continuidad de la primera derivada: {m - 1} ecuaciones.")
    print(f"  Continuidad de la segunda derivada: {m - 1} ecuaciones.")
    print("  Condiciones de borde:")
    for i, x, orden, valor in sistema["bordes"]:
        primas = "'" * orden
        print(f"    S_{i}{primas}({x}) = {valor}.")
    print(f"  Total: {2 * m} + {m - 1} + {m - 1} + 2 = {4 * m} ecuaciones.")
    print("La continuidad de S ya queda impuesta al interpolar los extremos compartidos.")

    print("\n3. ECUACIONES Y SISTEMA A*u = d")
    for i, (condicion, fila) in enumerate(zip(sistema["condiciones"], sistema["matriz"])):
        print(f"\nE{i + 1}. {condicion}")
        print(f"  {formatear_expresion(fila[:-1], sistema['variables'])} = {fila[-1]}")
    print("\nOrden de las incógnitas y de las columnas:")
    print("  u = (" + ", ".join(sistema["variables"]) + ")^T")


def eliminacion_gaussiana(
    matriz: list[list[Fraction]],
    variables: list[str],
    mostrar_pasos: bool = True,
) -> dict:
    """Resuelve [A|d] con pivoteo parcial y sustitución hacia atrás exactos.

    Trabaja sobre una copia. No usa inversas ni solucionadores externos.
    Con aritmética racional basta comparar el pivote con cero exactamente.
    """
    n = len(matriz)
    if n == 0 or len(variables) != n or any(len(fila) != n + 1 for fila in matriz):
        raise ValueError("La matriz ampliada debe tener n filas y n+1 columnas.")
    a = [[Fraction(valor) for valor in fila] for fila in matriz]
    operaciones = 0
    intercambios = 0
    if mostrar_pasos:
        print("\n4. ELIMINACIÓN GAUSSIANA CON PIVOTEO PARCIAL")
        print("Matriz ampliada inicial [A | d]:")
        print(formatear_matriz(a))

    for k in range(n):
        pivote = max(range(k, n), key=lambda i: abs(a[i][k]))
        if a[pivote][k] == 0:
            raise ValueError("El sistema no tiene solución única: se encontró un pivote nulo.")
        if mostrar_pasos:
            print(f"\nEtapa {k + 1}: columna {k + 1} ({variables[k]}).")
        if pivote != k:
            a[k], a[pivote] = a[pivote], a[k]
            intercambios += 1
            if mostrar_pasos:
                print(f"  Intercambio por pivoteo parcial: F{k + 1} <-> F{pivote + 1}")
                print(formatear_matriz(a))
        if mostrar_pasos:
            print(f"  Pivote: {a[k][k]}")
        for i in range(k + 1, n):
            if a[i][k] == 0:
                continue
            factor = a[i][k] / a[k][k]
            operaciones += 1
            if mostrar_pasos:
                print(f"  Multiplicador = ({a[i][k]}) / ({a[k][k]}) = {factor}")
                print(f"  Operación {operaciones}: F{i + 1} <- F{i + 1} - ({factor})*F{k + 1}")
            for j in range(k, n + 1):
                a[i][j] -= factor * a[k][j]
            if mostrar_pasos:
                print(formatear_matriz(a))

    if mostrar_pasos:
        print("\nMatriz triangular superior [U | d transformado]:")
        print(formatear_matriz(a))
        print("\n5. SUSTITUCIÓN HACIA ATRÁS")
    solucion = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        suma = sum((a[i][j] * solucion[j] for j in range(i + 1, n)), Fraction(0))
        solucion[i] = (a[i][-1] - suma) / a[i][i]
        if mostrar_pasos:
            terminos = " + ".join(
                f"({a[i][j]})*({solucion[j]})" for j in range(i + 1, n) if a[i][j] != 0
            ) or "0"
            print(f"  {variables[i]} = [({a[i][-1]}) - ({terminos})] / ({a[i][i]})")
            print(f"        = [({a[i][-1]}) - ({suma})] / ({a[i][i]}) = {solucion[i]}")
    return {
        "solucion": solucion,
        "matriz_escalonada": a,
        "iteraciones_eliminacion": operaciones,
        "iteraciones_sustitucion": n,
        "iteraciones_totales": operaciones + n,
        "intercambios": intercambios,
    }


def construir_spline(
    puntos: list[tuple[Fraction, Fraction]], mostrar_pasos: bool = True,
    *,
    condicion_inicial: tuple[int, Fraction] = (2, Fraction(0)),
    condicion_final: tuple[int, Fraction] = (2, Fraction(0)),
) -> dict:
    """Construye el spline con condiciones (orden, valor) en ambos extremos."""
    sistema = construir_sistema(puntos, condicion_inicial, condicion_final)
    if mostrar_pasos:
        mostrar_sistema(sistema)
    gauss = eliminacion_gaussiana(sistema["matriz"], sistema["variables"], mostrar_pasos)
    solucion = gauss["solucion"]
    ordenados = sistema["puntos"]
    tramos = [
        Tramo(ordenados[i][0], ordenados[i + 1][0], *solucion[4 * i:4 * i + 4])
        for i in range(len(ordenados) - 1)
    ]
    residuos = [
        sum((coef * valor for coef, valor in zip(fila[:-1], solucion)), Fraction(0)) - fila[-1]
        for fila in sistema["matriz"]
    ]
    return {"sistema": sistema, "gauss": gauss, "tramos": tramos, "residuos": residuos}


def mostrar_resultado(resultado: dict) -> None:
    gauss = resultado["gauss"]
    tramos = resultado["tramos"]
    print("\n6. CONJUNTO SOLUCIÓN DEL SISTEMA")
    for nombre, valor in zip(resultado["sistema"]["variables"], gauss["solucion"]):
        extra = f" (aprox. {aproximacion_decimal(valor)})" if valor.denominator != 1 else ""
        print(f"  {nombre} = {valor}{extra}")
    print("Orden: (" + ", ".join(resultado["sistema"]["variables"]) + ")")
    print("Conjunto solución = {(" + ", ".join(str(v) for v in gauss["solucion"]) + ")}")
    print(f"Operaciones de eliminación: {gauss['iteraciones_eliminacion']}")
    print(f"Sustituciones hacia atrás: {gauss['iteraciones_sustitucion']}")
    print(f"Iteraciones totales (eliminaciones + sustituciones): {gauss['iteraciones_totales']}")
    print(f"Intercambios de filas: {gauss['intercambios']}")

    print("\n7. FUNCIÓN SPLINE CÚBICO POR INTERVALOS")
    for i, t in enumerate(tramos):
        signo = "<=" if i == len(tramos) - 1 else "<"
        print(f"  S_{i}(x) = {t.ecuacion()}    si {t.x0} <= x {signo} {t.x1}")
    print(f"Dominio: [{tramos[0].x0}, {tramos[-1].x1}].")

    print("\n8. VERIFICACIÓN EXACTA")
    puntos = resultado["sistema"]["puntos"]
    print(" Tramo | x | y de la tabla | S_i(x) | Error absoluto")
    for i, t in enumerate(tramos):
        for x, y in puntos[i:i + 2]:
            valor = t.evaluar(x)
            print(f" {i} | {x} | {y} | {valor} | {abs(valor - y)}")
    for i in range(len(tramos) - 1):
        x = tramos[i].x1
        izq, der = tramos[i].derivada(x), tramos[i + 1].derivada(x)
        print(f"  Nodo x = {x}: S_{i}'({x}) = {izq}; S_{i + 1}'({x}) = {der}; diferencia = {abs(izq - der)}")
        izq2, der2 = tramos[i].segunda_derivada(x), tramos[i + 1].segunda_derivada(x)
        print(f"  Nodo x = {x}: S_{i}''({x}) = {izq2}; S_{i + 1}''({x}) = {der2}; diferencia = {abs(izq2 - der2)}")
    for extremo, (i, x, orden, esperado) in zip(
        ("inicial", "final"), resultado["sistema"]["bordes"]
    ):
        primas = "'" * orden
        obtenido = tramos[i].derivada(x) if orden == 1 else tramos[i].segunda_derivada(x)
        print(
            f"  Extremo {extremo}: S_{i}{primas}({x}) = {obtenido}; "
            f"valor pedido = {esperado}; diferencia = {abs(obtenido - esperado)}"
        )
    print(f"  Residuo máximo del sistema |A*u - d|: {max(abs(r) for r in resultado['residuos'])}")


def evaluar_spline(tramos: list[Tramo], x: Fraction) -> tuple[int, Fraction]:
    if not tramos:
        raise ValueError("Primero debe construir un spline con al menos 2 puntos.")
    for i, t in enumerate(tramos):
        if t.x0 <= x < t.x1 or (i == len(tramos) - 1 and x == t.x1):
            return i, t.evaluar(x)
    raise ValueError(
        f"x = {x} está fuera del dominio [{tramos[0].x0}, {tramos[-1].x1}]. "
        "No se realiza extrapolación."
    )


def mostrar_evaluacion(tramos: list[Tramo], x: Fraction) -> Fraction:
    i, valor = evaluar_spline(tramos, x)
    t = tramos[i]
    cubico, cuadratico, lineal = t.a * x**3, t.b * x**2, t.c * x
    print(f"\nEvaluación de S({x}):")
    print(f"  1) Se usa el tramo {i}, entre {t.x0} y {t.x1}.")
    print(f"     S_{i}(x) = {t.ecuacion()}")
    print(f"  2) S({x}) = ({t.a})*({x})^3 + ({t.b})*({x})^2 + ({t.c})*({x}) + ({t.d})")
    print(f"  3) ({x})^2 = {x**2}; ({x})^3 = {x**3}")
    print(f"  4) S({x}) = ({cubico}) + ({cuadratico}) + ({lineal}) + ({t.d})")
    print(f"  5) S({x}) = {valor}")
    if valor.denominator != 1:
        print(f"     Aproximación decimal: {aproximacion_decimal(valor)}")
    return valor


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


def leer_condiciones_borde(
    puntos: list[tuple[Fraction, Fraction]],
) -> tuple[tuple[int, Fraction], tuple[int, Fraction]]:
    print("\nCONDICIONES DE BORDE")
    print("En cada extremo puede fijar la primera (1) o segunda (2) derivada.")
    print("Enter en ambas preguntas usa la condición natural: segunda derivada = 0.")
    condiciones = []
    for extremo, x in [
        ("inicial", min(x for x, _ in puntos)),
        ("final", max(x for x, _ in puntos)),
    ]:
        print(f"\nExtremo {extremo}: x = {x}")
        while True:
            entrada = input("Orden de derivada [1/2, Enter = 2]: ").strip() or "2"
            if entrada in {"1", "2"}:
                orden = int(entrada)
                break
            print("Error: ingrese 1 para primera derivada o 2 para segunda derivada.")
        primas = "'" * orden
        while True:
            try:
                entrada = input(f"Valor de S{primas}({x}) [Enter = 0]: ").strip()
                valor = parsear_numero(entrada or "0")
                condiciones.append((orden, valor))
                break
            except ValueError as error:
                print(f"Error: {error}")
    return condiciones[0], condiciones[1]


def menu_evaluacion(tramos: list[Tramo]) -> None:
    print("\n9. EVALUACIÓN DEL SPLINE")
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
                valor = mostrar_evaluacion(tramos, x)
                break
            except ValueError as error:
                print(f"Error: {error}")
                print("Intente con otro valor de x.")
        while True:
            entrada = input("Valor exacto f(x) para calcular error (opcional, Enter para omitir): ").strip()
            if not entrada:
                break
            try:
                real = parsear_numero(entrada)
                error = abs(real - valor)
                print(f"Error absoluto: {error} (aprox. {aproximacion_decimal(error)})")
                if real == 0:
                    print("Error porcentual: indefinido (valor de referencia igual a cero).")
                else:
                    porcentual = error / abs(real) * 100
                    print(f"Error porcentual: {porcentual} % (aprox. {aproximacion_decimal(porcentual)} %)")
                break
            except ValueError as error:
                print(f"Error: {error}")


def main() -> None:
    print("=== INTERPOLACIÓN MEDIANTE SPLINE CÚBICO ===")
    try:
        puntos = leer_puntos()
        inicial, final = leer_condiciones_borde(puntos)
        resultado = construir_spline(
            puntos, condicion_inicial=inicial, condicion_final=final
        )
        mostrar_resultado(resultado)
        menu_evaluacion(resultado["tramos"])
    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")
    except ValueError as error:
        print(f"\nError al construir el spline: {error}")


if __name__ == "__main__":
    main()
