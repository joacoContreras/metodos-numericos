"""Entrada matemática validada y presentación común a los métodos numéricos."""

from __future__ import annotations

import ast
import math
import operator
from fractions import Fraction
from typing import Callable

Funcion = Callable[[float], float]
FUNCIONES = {
    "sin": math.sin, "sen": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "exp": math.exp, "ln": math.log, "log": math.log,
    "log10": math.log10, "sqrt": math.sqrt, "raiz": math.sqrt, "abs": abs,
}
CONSTANTES = {"pi": math.pi, "e": math.e}
OPERACIONES = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}


def numero(valor: object, nombre: str = "valor") -> float:
    """Convierte a float y rechaza NaN, infinitos y valores no reales."""
    try:
        if isinstance(valor, bool):
            raise ValueError
        real = float(valor)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{nombre} debe ser un número real finito.") from error
    if not math.isfinite(real):
        raise ValueError(f"{nombre} debe ser un número real finito.")
    return real


def parsear_numero(texto: str) -> float:
    try:
        return numero(Fraction(texto.strip().replace(",", ".")))
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise ValueError("Ingrese un número finito: -2, 1.5, 1,5 o 1/3.") from error


def formato(valor: float, digitos: int = 12) -> str:
    valor = 0.0 if valor == 0 else valor
    return f"{valor:.{digitos}g}"


def entero(valor: int, nombre: str, minimo: int = 1) -> int:
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < minimo:
        raise ValueError(f"{nombre} debe ser un entero mayor o igual a {minimo}.")
    return valor


def parsear_expresion(texto: str, variables: tuple[str, ...]) -> Callable[..., float]:
    """Interpreta aritmética real con un conjunto explícito de variables."""
    try:
        arbol = ast.parse(texto.strip().replace("^", "**"), mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Función inválida. Ejemplo: exp(-x^2) + 2*x.") from error
    if len(list(ast.walk(arbol))) > 200:
        raise ValueError("La expresión es demasiado larga; divídala en partes.")

    nombres = {*variables, *CONSTANTES}

    def validar(nodo: ast.AST) -> None:
        if isinstance(nodo, ast.Constant) and type(nodo.value) in (int, float):
            numero(nodo.value, "Constante")
        elif isinstance(nodo, ast.Name) and nodo.id in nombres:
            pass
        elif isinstance(nodo, ast.BinOp) and type(nodo.op) in OPERACIONES:
            validar(nodo.left)
            validar(nodo.right)
        elif isinstance(nodo, ast.UnaryOp) and isinstance(nodo.op, (ast.UAdd, ast.USub)):
            validar(nodo.operand)
        elif (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name)
              and nodo.func.id in FUNCIONES and len(nodo.args) == 1 and not nodo.keywords):
            validar(nodo.args[0])
        else:
            permitidas = ", ".join(variables)
            raise ValueError(f"Use solo {permitidas}, números, aritmética y funciones matemáticas permitidas.")

    def evaluar_nodo(nodo: ast.AST, valores: dict[str, float]) -> float:
        if isinstance(nodo, ast.Constant):
            return float(nodo.value)
        if isinstance(nodo, ast.Name):
            return valores[nodo.id] if nodo.id in valores else CONSTANTES[nodo.id]
        if isinstance(nodo, ast.BinOp):
            return OPERACIONES[type(nodo.op)](
                evaluar_nodo(nodo.left, valores), evaluar_nodo(nodo.right, valores)
            )
        if isinstance(nodo, ast.UnaryOp):
            valor = evaluar_nodo(nodo.operand, valores)
            return -valor if isinstance(nodo.op, ast.USub) else valor
        return FUNCIONES[nodo.func.id](evaluar_nodo(nodo.args[0], valores))

    def evaluar(*argumentos: float) -> float:
        valores = dict(zip(variables, argumentos, strict=True))
        return evaluar_nodo(arbol.body, valores)

    validar(arbol.body)
    return evaluar


def parsear_funcion(texto: str) -> Funcion:
    expresion = parsear_expresion(texto, ("x",))
    return lambda x: expresion(x)


def evaluar_real(funcion: Callable[..., float], argumentos: tuple[float, ...], nombre: str) -> float:
    try:
        return numero(funcion(*argumentos), nombre)
    except (ValueError, TypeError, ArithmeticError) as error:
        valores = ", ".join(map(formato, argumentos))
        raise ValueError(f"No se pudo evaluar {nombre}({valores}). {error}") from error


def limites(a: float, b: float) -> tuple[float, float]:
    a, b = numero(a, "a"), numero(b, "b")
    numero(b - a, "Longitud orientada del intervalo")
    return a, b


def malla(a: float, b: float, n: int) -> list[float]:
    a, b = limites(a, b)
    entero(n, "n")
    xs = [a + (b - a) * (i / n) for i in range(n)] + [b]
    if a != b and any(x == y for x, y in zip(xs, xs[1:])):
        raise ValueError("La malla tiene nodos indistinguibles en coma flotante; reduzca n o reescale x.")
    return xs


def validar_puntos(puntos: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Valida puntos monótonos y conserva la orientación ingresada."""
    if len(puntos) < 2:
        raise ValueError("Se necesitan al menos dos puntos.")
    tabla = [(numero(x, "x"), numero(y, "y")) for x, y in puntos]
    signo = 1 if tabla[-1][0] > tabla[0][0] else -1
    if any(signo * (q[0] - p[0]) <= 0 for p, q in zip(tabla, tabla[1:])):
        raise ValueError("Las x deben ser estrictamente crecientes o decrecientes, sin repetirse.")
    limites(tabla[0][0], tabla[-1][0])
    return tabla


def leer_numero(mensaje: str, defecto: float | None = None) -> float:
    while True:
        entrada = input(mensaje).strip()
        if not entrada and defecto is not None:
            return defecto
        try:
            return parsear_numero(entrada)
        except ValueError as error:
            print(f"Error: {error}")


def leer_entero(mensaje: str, minimo: int = 1, defecto: int | None = None) -> int:
    while True:
        entrada = input(mensaje).strip()
        try:
            valor = defecto if not entrada and defecto is not None else int(entrada)
            return entero(valor, "El valor", minimo)
        except ValueError as error:
            print(f"Error: ingrese un entero >= {minimo}. {error}")


def elegir(mensaje: str, opciones: tuple[str, ...], defecto: str) -> str:
    while True:
        valor = input(mensaje).strip().lower() or defecto
        if valor in opciones:
            return valor
        print("Opciones válidas: " + ", ".join(opciones))


def leer_expresion(
    mensaje: str, variables: tuple[str, ...], *, opcional: bool = False,
) -> Callable[..., float] | None:
    while True:
        entrada = input(mensaje).strip()
        if not entrada and opcional:
            return None
        try:
            if opcional:
                try:
                    valor = parsear_numero(entrada)
                except ValueError:
                    pass
                else:
                    return lambda *argumentos: valor
            return parsear_expresion(entrada, variables)
        except ValueError as error:
            print(f"Error: {error}")


def leer_tabla(
    cantidad: int | None = None, *, mensaje_orden: str = "Ingrese los puntos en orden creciente o decreciente.",
) -> list[tuple[float, float]]:
    while True:
        n = cantidad if cantidad is not None else leer_entero("Cantidad de puntos (>=2): ", 2)
        print(mensaje_orden)
        print("Formato: x y o x; y. Ejemplo: 1/2; 2,75")
        puntos = []
        for i in range(n):
            while True:
                entrada = input(f"Punto {i}: ")
                partes = entrada.split(";") if ";" in entrada else entrada.split()
                try:
                    if len(partes) != 2:
                        raise ValueError("Ingrese exactamente x e y.")
                    x, y = map(parsear_numero, partes)
                    puntos.append((x, y))
                    break
                except ValueError as error:
                    print(f"Error: {error}")
        try:
            return validar_puntos(puntos)
        except ValueError as error:
            print(f"Error: {error} Vuelva a ingresar la tabla.")


def calcular_errores(aproximado: float, exacto: float | None) -> dict:
    """Devuelve el error con signo, su magnitud y su porcentaje relativo."""
    error = None if exacto is None else exacto - aproximado
    absoluto = None if error is None else abs(error)
    porcentaje = absoluto / abs(exacto) * 100 if exacto else None
    return {"exacto": exacto, "error_verdadero": error,
            "error_exacto": absoluto, "error_porcentual": porcentaje}


def mostrar_errores(errores: dict, sangria: str = "") -> None:
    exacto = errores["exacto"]
    if exacto is None:
        print(f"{sangria}Sin valor de referencia para calcular el error verdadero.")
        return
    print(f"{sangria}Valor exacto de referencia = {formato(exacto)}")
    print(f"{sangria}Error verdadero (exacto − aproximado) = {formato(errores['error_verdadero'])}")
    print(f"{sangria}Error exacto (absoluto) = {formato(errores['error_exacto'])}")
    porcentaje = errores["error_porcentual"]
    texto = "indefinido con referencia cero" if porcentaje is None else f"{formato(porcentaje)} %"
    print(f"{sangria}Error relativo porcentual = {texto}")
