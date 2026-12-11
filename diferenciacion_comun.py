"""Derivadas y operadores de diferencias finitas sobre nodos equidistantes."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

from numericos_comun import (
    Funcion, calcular_errores, elegir, entero, evaluar_real, formato, leer_entero,
    leer_expresion, leer_numero, leer_tabla, mostrar_errores, numero, validar_puntos,
)

DIRECCIONES = {"adelante": "hacia adelante", "atras": "hacia atrás", "centrado": "centrado"}
OPERADORES = {
    "adelante": ("Δ", "Δ_h f(x) = f(x+h) − f(x)"),
    "atras": ("∇", "∇_h f(x) = f(x) − f(x−h)"),
    "centrado": ("δ", "δ_h f(x) = f(x+h/2) − f(x−h/2)"),
}
Fila = tuple[int | Fraction, Fraction, float, float]


class EsquemaDiferencias(NamedTuple):
    direccion: str
    orden: int
    precision: int
    coeficientes: tuple[tuple[int | Fraction, Fraction], ...]
    es_operador: bool = False


def esquema_derivada(direccion: str, orden: int, precision: int | None = None) -> EsquemaDiferencias:
    """Construye pesos racionales derivando las bases del interpolante de Lagrange."""
    if direccion not in DIRECCIONES:
        raise ValueError("Elija la dirección adelante, atras o centrado.")
    entero(orden, "Orden de la derivada")
    centrado = direccion == "centrado"
    if precision is None:
        precision = 2 if centrado else 1
    entero(precision, "Orden de precisión")
    if centrado:
        if precision % 2:
            raise ValueError("El orden de precisión del esquema centrado debe ser par.")
        radio = (orden + precision - 1) // 2
        desplazamientos = range(-radio, radio + 1)
    elif direccion == "atras":
        desplazamientos = range(1 - orden - precision, 1)
    else:
        desplazamientos = range(orden + precision)

    coeficientes = []
    factorial = math.factorial(orden)
    for d in desplazamientos:
        polinomio = [1] + [0] * orden
        denominador = 1
        for otro in desplazamientos:
            if otro == d:
                continue
            # Multiplicar por (t - otro), conservando hasta el coeficiente de t**orden.
            for grado in range(orden, 0, -1):
                polinomio[grado] = polinomio[grado - 1] - otro * polinomio[grado]
            polinomio[0] *= -otro
            denominador *= d - otro
        coeficientes.append((d, Fraction(factorial * polinomio[orden], denominador)))
    return EsquemaDiferencias(direccion, orden, precision, tuple(coeficientes))


def esquema_operador(direccion: str, orden: int) -> EsquemaDiferencias:
    """Iterar una diferencia equivale a expandir el binomio de desplazamientos."""
    if direccion not in OPERADORES:
        raise ValueError("Elija la dirección adelante, atras o centrado.")
    entero(orden, "Orden del operador")
    centros = {"adelante": 0, "atras": orden, "centrado": Fraction(orden, 2)}
    coeficientes = tuple(
        (j - centros[direccion], Fraction((-1)**(orden - j) * math.comb(orden, j)))
        for j in range(orden + 1)
    )
    return EsquemaDiferencias(direccion, orden, 2 if direccion == "centrado" else 1,
                              coeficientes, es_operador=True)


def datos_tabla(
    esquema: EsquemaDiferencias, puntos: list[tuple[float, float]],
) -> tuple[float, float, list[Fila]]:
    tabla = validar_puntos(puntos)
    if tabla[0][0] > tabla[-1][0]:
        tabla.reverse()
    activos = [(d, w) for d, w in esquema.coeficientes if w]
    if len(tabla) == len(esquema.coeficientes):
        coeficientes = esquema.coeficientes
    elif len(tabla) == len(activos):
        coeficientes = activos
    else:
        raise ValueError(f"El esquema necesita {len(activos)} nodos con peso distinto de cero.")

    desplazamientos = [d for d, _ in coeficientes]
    xs = [x for x, _ in tabla]
    h = (xs[-1] - xs[0]) / float(desplazamientos[-1] - desplazamientos[0])
    if h <= 0:
        raise ValueError("El paso de la tabla se perdió por redondeo. Reescale las x.")
    tolerancia = min(h * 1e-6, 4 * max(math.ulp(x) for x in xs))
    for i, (d0, d1) in enumerate(zip(desplazamientos, desplazamientos[1:])):
        if not math.isclose(xs[i + 1] - xs[i], float(d1 - d0) * h,
                            abs_tol=tolerancia, rel_tol=1e-9):
            raise ValueError("Las x de la tabla deben respetar las separaciones del esquema.")
    x = xs[desplazamientos.index(0)] if 0 in desplazamientos else xs[0] - float(desplazamientos[0]) * h
    return x, h, [(d, w, xi, yi) for (d, w), (xi, yi) in zip(coeficientes, tabla) if w]


def datos_funcion(esquema: EsquemaDiferencias, funcion: Funcion, x: float, h: float) -> list[Fila]:
    if h <= 0:
        raise ValueError("El paso h debe ser positivo.")
    filas = []
    anterior = None
    for d, w in esquema.coeficientes:
        desplazamiento = float(d) * h
        xi = numero(x + desplazamiento, "Nodo del esquema")
        if xi == anterior or not math.isclose(xi - x, desplazamiento, abs_tol=1e-6 * h, rel_tol=1e-9):
            raise ValueError("El paso pierde precisión en torno a x. Aumente h o reescale las x.")
        anterior = xi
        if w:
            filas.append((d, w, xi, evaluar_real(funcion, (xi,), "f")))
    return filas


def aplicar_esquema(
    esquema: EsquemaDiferencias, funcion: Funcion | None = None,
    x: float | None = None, h: float | None = None, *,
    puntos: list[tuple[float, float]] | None = None, exacta: Funcion | float | None = None,
    comparar_pasos: bool = False, mostrar_pasos: bool = True,
) -> dict:
    if puntos is not None:
        if funcion is not None or x is not None or h is not None:
            raise ValueError("Ingrese la tabla o la función con x y h.")
        if comparar_pasos:
            raise ValueError("La comparación con h/2 requiere una función.")
        x, h, datos = datos_tabla(esquema, puntos)
    else:
        if funcion is None or x is None or h is None:
            raise ValueError("Ingrese una función con x y h o una tabla.")
        x, h = numero(x, "x"), numero(h, "h")
        datos = datos_funcion(esquema, funcion, x, h)

    orden = esquema.orden
    try:
        divisor = numero(h**orden, "h elevado al orden de la derivada")
    except OverflowError as error:
        raise ValueError("h elevado al orden de la derivada queda fuera del rango numérico.") from error
    if divisor == 0:
        raise ValueError("h elevado al orden de la derivada queda fuera del rango numérico.")

    # Como los pesos suman cero, centrar las ordenadas evita error al derivar constantes.
    base = min(datos, key=lambda fila: abs(fila[0]))[3]
    tabla = [{"d": d, "peso": w, "x": xi, "y": yi,
              "aporte": numero(float(w) * (yi - base), "Aporte del nodo")}
             for d, w, xi, yi in datos]
    numerador = math.fsum(fila["aporte"] for fila in tabla)
    derivada = numero(numerador / divisor, "Derivada aproximada")

    if mostrar_pasos:
        print(f"\n1. ESQUEMA {DIRECCIONES[esquema.direccion].upper()}")
        print(f"x = {formato(x)} | h = {formato(h)} | derivada de orden {orden} | "
              f"error de truncamiento O(h^{esquema.precision})")
        if esquema.es_operador:
            simbolo, definicion = OPERADORES[esquema.direccion]
            print(definicion)
            print(f"Iteraciones del operador {simbolo}_h = {orden}. Pesos de la expansión binomial.")
        else:
            print("Cada peso w_j es la derivada de orden m de la base de Lagrange en el desplazamiento 0.")
        print("f^(m)(x) ≈ [Σ w_j*f(x + d_j*h)] / h^m")
        print(f"\n2. EVALUACIONES Y APORTES   w_j * (f(x_j) − C), con C = {formato(base)} y Σ w_j = 0")
        print(f"{'d_j':>8} | {'x_j':>15} | {'f(x_j)':>15} | {'w_j':>12} | {'Aporte':>15}")
        for fila in tabla:
            print(f"{str(fila['d']):>8} | {formato(fila['x'], 8):>15} | {formato(fila['y'], 8):>15} | "
                  f"{str(fila['peso']):>12} | {formato(fila['aporte'], 8):>15}")
        sustitucion = " + ".join(f"({formato(fila['aporte'])})" for fila in tabla)
        print(f"\n3. SUSTITUCIÓN   [{sustitucion}] / {formato(h)}^{orden}")
        if esquema.es_operador:
            print(f"{simbolo}_h^{orden} f({formato(x)}) = {formato(numerador)}")
        print(f"RESULTADO   f^({orden})({formato(x)}) ≈ {formato(derivada)}")

    referencia = evaluar_real(exacta, (x,), "derivada exacta") if callable(exacta) else exacta
    if referencia is not None:
        referencia = numero(referencia, "Derivada exacta")
    errores = calcular_errores(derivada, referencia)
    if mostrar_pasos:
        mostrar_errores(errores)

    error_estimado = None
    if comparar_pasos:
        refinada = aplicar_esquema(esquema, funcion, x, h / 2, mostrar_pasos=False)["derivada"]
        error_estimado = abs(refinada - derivada) / (1 - 2.0**(-esquema.precision))
        if mostrar_pasos:
            print(f"\nCOMPARACIÓN CON h/2   f^({orden})({formato(x)}) ≈ {formato(refinada)}")
            print(f"Error absoluto estimado para h (Richardson) ≈ {formato(error_estimado)}")
    return {"derivada": derivada, "operador": numerador if esquema.es_operador else None,
            "x": x, "h": h, "orden": orden, "precision": esquema.precision,
            "tabla": tabla, "error_estimado": error_estimado, **errores}


def diferenciar(
    funcion: Funcion | None = None, x: float | None = None, h: float | None = None, *,
    direccion: str = "centrado", orden: int = 1, precision: int | None = None, **opciones,
) -> dict:
    """Aproxima f^(orden)(x) con función o puntos y la precisión solicitada."""
    return aplicar_esquema(esquema_derivada(direccion, orden, precision), funcion, x, h, **opciones)


def operador_diferencias(
    funcion: Funcion | None = None, x: float | None = None, h: float | None = None, *,
    direccion: str = "adelante", orden: int = 1, **opciones,
) -> dict:
    """Calcula el operador iterado y su aproximación de f^(orden)(x)."""
    return aplicar_esquema(esquema_operador(direccion, orden), funcion, x, h, **opciones)


def consola_diferenciacion(
    titulo: str, *, direccion: str | None = None, orden_base: int = 1, operadores: bool = False,
) -> None:
    print(f"=== {titulo} ===")
    try:
        if direccion is None:
            opcion = elegir("Dirección [1=adelante, 2=atrás, 3=centrada, Enter=3] > ", ("1", "2", "3"), "3")
            direccion = tuple(DIRECCIONES)[int(opcion) - 1]
        nombre_orden = "del operador" if operadores else "de la derivada"
        orden = leer_entero(f"Orden {nombre_orden} [Enter={orden_base}] > ", defecto=orden_base)
        if operadores:
            esquema = esquema_operador(direccion, orden)
        else:
            precision_base = 2 if direccion == "centrado" else 1
            while True:
                precision = leer_entero(f"Orden de precisión p en O(h^p) [Enter={precision_base}] > ",
                                        defecto=precision_base)
                try:
                    esquema = esquema_derivada(direccion, orden, precision)
                    break
                except ValueError as error:
                    print(f"Error. {error}")

        modo = elegir("Entrada [1=función, 2=tabla, Enter=1] > ", ("1", "2"), "1")
        funcion = x = h = puntos = None
        comparar = False
        if modo == "1":
            print("Use ^ o **, multiplicación explícita y punto decimal. Ejemplos: sen(x), exp(-x^2).")
            funcion = leer_expresion("f(x) = ", ("x",))
            x = leer_numero("Punto de evaluación x = ")
            h = leer_numero("Paso h positivo = ")
            comparar = elegir("¿Estimar el error comparando con h/2? [s/n, Enter=n] > ", ("s", "n"), "n") == "s"
        else:
            nodos = [str(d) for d, w in esquema.coeficientes if w]
            if len(nodos) < len(esquema.coeficientes):
                incluir = elegir("¿Incluir nodos con peso cero? [s/n, Enter=n] > ", ("s", "n"), "n")
                if incluir == "s":
                    nodos = [str(d) for d, _ in esquema.coeficientes]
            print("Ingrese los valores en x + d_j*h para d_j = " + ", ".join(nodos) + ".")
            print("La posición x y el paso h se deducen de las abscisas ingresadas.")
            puntos = leer_tabla(len(nodos))
        exacta = leer_expresion("Derivada exacta (valor o fórmula en x) [Enter=omitir] > ", ("x",), opcional=True)
        aplicar_esquema(esquema, funcion, x, h, puntos=puntos, exacta=exacta, comparar_pasos=comparar)
    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")
    except (ValueError, ArithmeticError) as error:
        print(f"\nNo se pudo completar la diferenciación. {error}")
