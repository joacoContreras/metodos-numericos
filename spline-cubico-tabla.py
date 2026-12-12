"""Spline cúbico con paso a paso y generación de tabla equiespaciada con errores.

Ejecución: python3 spline-cubico-tabla.py

Entradas admitidas:
1. Función f(x) + nodos x no equiespaciados (construye la tabla x | f(x) y usa
   f(x) como referencia exacta en la tabla equiespaciada).
2. Tabla x | f(x) ingresada manualmente (con nodos x no equiespaciados) y una
   función exacta f(x) opcional para evaluar errores en toda la malla.

Resuelve el spline mediante el sistema tridiagonal de segundas derivadas (M_i)
por eliminación gaussiana paso a paso, muestra cada tramo S_i(x) (forma local y
expandida), verifica interpolación/continuidad y genera la tabla equiespaciada
para un paso h dado mostrando x, S(x), f(x) exacto y los errores.
También calcula una tabla de derivadas del spline mediante diferencias finitas
hacia adelante, centradas y hacia atrás según la posición en la malla.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from numericos_comun import (
    Funcion,
    calcular_errores,
    elegir,
    entero,
    evaluar_real,
    formato,
    leer_entero,
    leer_expresion,
    numero,
    parsear_expresion,
    parsear_funcion,
    parsear_numero,
)

TOLERANCIA_CERO = 1e-13
TOLERANCIA_MALLA = 1e-11
MAX_PUNTOS_TABLA = 10000


def normalizar_cero(valor: float, tol: float = TOLERANCIA_CERO) -> float:
    """Evita mostrar -0 o residuos numéricos menores a tol."""
    return 0.0 if abs(valor) < tol else float(valor)


def parsear_valor_real(texto: str) -> float:
    """Interpreta enteros, decimales (punto/coma), fracciones o expresiones constantes (ej. pi/4)."""
    limpio = texto.strip()
    if not limpio:
        raise ValueError("Ingrese un valor numérico.")
    try:
        return parsear_numero(limpio)
    except ValueError:
        pass
    try:
        expr = parsear_expresion(limpio.replace(",", "."), ())
        return evaluar_real(expr, (), "valor")
    except ValueError as error:
        raise ValueError(
            "Ingrese un número real válido (ej.: -2, 1.5, 1,5, 1/3, pi/4)."
        ) from error


def imprimir_tabla(
    titulo: str,
    encabezados: Sequence[str],
    filas: Sequence[Sequence[str]],
    alineaciones: Sequence[str] | None = None,
) -> None:
    """Imprime una tabla alineada con bordes ASCII y anchos dinámicos."""
    if alineaciones is None:
        alineaciones = ["<"] * len(encabezados)
    anchos = [
        max(len(str(enc)), *(len(str(fila[col])) for fila in filas))
        if filas
        else len(str(enc))
        for col, enc in enumerate(encabezados)
    ]
    separador = "+-" + "-+-".join("-" * ancho for ancho in anchos) + "-+"

    def formatear_fila(celdas: Sequence[str]) -> str:
        partes = [
            f"{str(celda):>{ancho}}" if al == ">" else f"{str(celda):<{ancho}}"
            for celda, ancho, al in zip(celdas, anchos, alineaciones)
        ]
        return "| " + " | ".join(partes) + " |"

    print(f"\n{titulo}")
    print(separador)
    print(formatear_fila(encabezados))
    print(separador)
    for fila in filas:
        print(formatear_fila(fila))
    print(separador)


def formatear_polinomio(
    coeficientes: Sequence[float],
    terminos: Sequence[str],
    digitos: int = 8,
) -> str:
    """Construye la representación legible de un polinomio omitiendo coeficientes nulos."""
    partes: list[str] = []
    for coef_raw, nombre in zip(coeficientes, terminos):
        coef = normalizar_cero(coef_raw)
        if coef == 0.0:
            continue
        mag = abs(coef)
        if not nombre:
            termino = formato(mag, digitos)
        elif abs(mag - 1.0) < TOLERANCIA_CERO:
            termino = nombre
        else:
            termino = f"{formato(mag, digitos)}*{nombre}"
        if not partes:
            partes.append(f"-{termino}" if coef < 0 else termino)
        else:
            partes.append(f"{'-' if coef < 0 else '+'} {termino}")
    return " ".join(partes) or "0"


def formatear_matriz(matriz: Sequence[Sequence[float]], digitos: int = 8) -> str:
    """Alinea una matriz ampliada [A | b] para mostrar pasos de eliminación gaussiana."""
    textos = [
        [formato(normalizar_cero(valor), digitos) for valor in fila]
        for fila in matriz
    ]
    anchos = [max(len(fila[j]) for fila in textos) for j in range(len(textos[0]))]
    lineas = []
    for i, fila in enumerate(textos):
        izquierda = "  ".join(val.rjust(anchos[j]) for j, val in enumerate(fila[:-1]))
        lineas.append(f"F{i + 1}: [ {izquierda} | {fila[-1].rjust(anchos[-1])} ]")
    return "\n".join(lineas)


@dataclass(frozen=True)
class TramoCubico:
    """Representa el polinomio cúbico S_i(x) en el intervalo [x0, x1]."""

    indice: int
    x0: float
    x1: float
    h: float
    A: float
    B: float
    C: float
    D: float
    a: float
    b: float
    c: float
    d: float

    @classmethod
    def desde_momentos(
        cls,
        indice: int,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        M0: float,
        M1: float,
    ) -> TramoCubico:
        h = x1 - x0
        D = y0
        B = M0 / 2.0
        A = (M1 - M0) / (6.0 * h)
        C = (y1 - y0) / h - h * (2.0 * M0 + M1) / 6.0

        # Expansión de A*(x - x0)^3 + B*(x - x0)^2 + C*(x - x0) + D a potencias de x.
        a = A
        b = B - 3.0 * A * x0
        c = C - 2.0 * B * x0 + 3.0 * A * x0 * x0
        d = D - C * x0 + B * x0 * x0 - A * x0 * x0 * x0
        return cls(
            indice=indice,
            x0=x0,
            x1=x1,
            h=h,
            A=normalizar_cero(A),
            B=normalizar_cero(B),
            C=normalizar_cero(C),
            D=normalizar_cero(D),
            a=normalizar_cero(a),
            b=normalizar_cero(b),
            c=normalizar_cero(c),
            d=normalizar_cero(d),
        )

    def evaluar(self, x: float) -> float:
        dx = x - self.x0
        return ((self.A * dx + self.B) * dx + self.C) * dx + self.D

    def derivada(self, x: float) -> float:
        dx = x - self.x0
        return (3.0 * self.A * dx + 2.0 * self.B) * dx + self.C

    def segunda_derivada(self, x: float) -> float:
        dx = x - self.x0
        return 6.0 * self.A * dx + 2.0 * self.B

    def variable_desplazada(self, digitos: int = 8) -> str:
        x0_norm = normalizar_cero(self.x0)
        if x0_norm == 0.0:
            return "x"
        if x0_norm > 0:
            return f"(x - {formato(x0_norm, digitos)})"
        return f"(x + {formato(abs(x0_norm), digitos)})"

    def ecuacion_local(self, digitos: int = 8) -> str:
        u = self.variable_desplazada(digitos)
        return formatear_polinomio(
            [self.A, self.B, self.C, self.D],
            [f"{u}^3", f"{u}^2", u, ""],
            digitos,
        )

    def ecuacion_expandida(self, digitos: int = 8) -> str:
        return formatear_polinomio(
            [self.a, self.b, self.c, self.d],
            ["x^3", "x^2", "x", ""],
            digitos,
        )


def preparar_tabla_entrada(
    *,
    funcion: Funcion | str | None = None,
    x_nodos: Sequence[float] | None = None,
    puntos: Sequence[tuple[float, float]] | None = None,
    funcion_exacta: Funcion | str | None = None,
) -> tuple[list[tuple[float, float]], Funcion | None]:
    """Valida, construye y ordena por x la tabla de puntos de entrada."""
    fn_eval: Funcion | None = (
        parsear_funcion(funcion) if isinstance(funcion, str) else funcion
    )
    fn_exacta: Funcion | None = (
        parsear_funcion(funcion_exacta)
        if isinstance(funcion_exacta, str)
        else funcion_exacta
    )
    if fn_exacta is None:
        fn_exacta = fn_eval

    if puntos is not None:
        crudos = [(numero(x, "x"), numero(y, "f(x)")) for x, y in puntos]
    elif fn_eval is not None and x_nodos is not None:
        xs_validos = [numero(x, "x") for x in x_nodos]
        crudos = [(x, evaluar_real(fn_eval, (x,), "f")) for x in xs_validos]
    else:
        raise ValueError(
            "Debe proporcionar una tabla de puntos (x, y) o una función junto con los nodos x."
        )

    if len(crudos) < 2:
        raise ValueError("Se necesitan al menos 2 puntos para construir un spline cúbico.")

    ordenados = sorted(crudos, key=lambda par: par[0])
    for (x_izq, _), (x_der, _) in zip(ordenados, ordenados[1:]):
        if x_der - x_izq <= 0.0:
            raise ValueError(f"Las abscisas x deben ser distintas (valor repetido: {formato(x_izq)}).")

    return ordenados, fn_exacta


def construir_sistema_momentos(
    puntos: Sequence[tuple[float, float]],
    condicion_inicial: tuple[int, float] = (2, 0.0),
    condicion_final: tuple[int, float] = (2, 0.0),
) -> dict:
    """Arma el sistema tridiagonal para M_i = S''(x_i) con nodos posiblemente no equiespaciados."""
    n = len(puntos)
    if n < 2:
        raise ValueError("Se necesitan al menos 2 puntos.")
    m = n - 1
    hs = [puntos[i + 1][0] - puntos[i][0] for i in range(m)]
    pendientes = [(puntos[i + 1][1] - puntos[i][1]) / hs[i] for i in range(m)]
    variables = [f"M_{i}" for i in range(n)]

    matriz: list[list[float]] = []
    ecuaciones_texto: list[str] = []

    orden_ini, val_ini = condicion_inicial[0], numero(condicion_inicial[1], "Condición inicial")
    if orden_ini not in (1, 2):
        raise ValueError("El orden de la derivada de borde debe ser 1 o 2.")
    fila_ini = [0.0] * (n + 1)
    if orden_ini == 2:
        fila_ini[0] = 1.0
        fila_ini[-1] = val_ini
        ecuaciones_texto.append(f"Borde inicial (S''(x_0) = {formato(val_ini)}): M_0 = {formato(val_ini)}")
    else:
        rhs = 6.0 * (pendientes[0] - val_ini)
        fila_ini[0] = 2.0 * hs[0]
        fila_ini[1] = hs[0]
        fila_ini[-1] = rhs
        ecuaciones_texto.append(
            f"Borde inicial (S'(x_0) = {formato(val_ini)}): "
            f"2*({formato(hs[0])})*M_0 + ({formato(hs[0])})*M_1 = "
            f"6*(({formato(pendientes[0])}) - ({formato(val_ini)})) = {formato(rhs)}"
        )
    matriz.append(fila_ini)

    for i in range(1, m):
        h_prev = hs[i - 1]
        h_act = hs[i]
        diag = 2.0 * (h_prev + h_act)
        rhs = 6.0 * (pendientes[i] - pendientes[i - 1])
        fila = [0.0] * (n + 1)
        fila[i - 1] = h_prev
        fila[i] = diag
        fila[i + 1] = h_act
        fila[-1] = rhs
        matriz.append(fila)
        ecuaciones_texto.append(
            f"Nodo interno i={i} (x={formato(puntos[i][0])}): "
            f"({formato(h_prev)})*M_{i - 1} + ({formato(diag)})*M_{i} + ({formato(h_act)})*M_{i + 1} = "
            f"6*(({formato(pendientes[i])}) - ({formato(pendientes[i - 1])})) = {formato(rhs)}"
        )

    orden_fin, val_fin = condicion_final[0], numero(condicion_final[1], "Condición final")
    if orden_fin not in (1, 2):
        raise ValueError("El orden de la derivada de borde debe ser 1 o 2.")
    fila_fin = [0.0] * (n + 1)
    if orden_fin == 2:
        fila_fin[m] = 1.0
        fila_fin[-1] = val_fin
        ecuaciones_texto.append(f"Borde final (S''(x_{m}) = {formato(val_fin)}): M_{m} = {formato(val_fin)}")
    else:
        h_ult = hs[m - 1]
        rhs = 6.0 * (val_fin - pendientes[m - 1])
        fila_fin[m - 1] = h_ult
        fila_fin[m] = 2.0 * h_ult
        fila_fin[-1] = rhs
        ecuaciones_texto.append(
            f"Borde final (S'(x_{m}) = {formato(val_fin)}): "
            f"({formato(h_ult)})*M_{m - 1} + 2*({formato(h_ult)})*M_{m} = "
            f"6*(({formato(val_fin)}) - ({formato(pendientes[m - 1])})) = {formato(rhs)}"
        )
    matriz.append(fila_fin)

    return {
        "puntos": list(puntos),
        "hs": hs,
        "pendientes": pendientes,
        "variables": variables,
        "matriz": matriz,
        "ecuaciones": ecuaciones_texto,
        "bordes": [
            ("inicial", 0, puntos[0][0], orden_ini, val_ini),
            ("final", m - 1, puntos[-1][0], orden_fin, val_fin),
        ],
    }


def eliminacion_gaussiana_pasos(
    matriz: Sequence[Sequence[float]],
    variables: Sequence[str],
    mostrar_pasos: bool = True,
) -> dict:
    """Resuelve [A | b] mediante eliminación gaussiana con pivoteo parcial."""
    n = len(matriz)
    if n == 0 or len(variables) != n or any(len(fila) != n + 1 for fila in matriz):
        raise ValueError("La matriz ampliada debe ser de tamaño n x (n + 1).")

    a = [[float(v) for v in fila] for fila in matriz]
    operaciones = 0
    intercambios = 0

    if mostrar_pasos:
        print("\n4. ELIMINACIÓN GAUSSIANA PARA OBTENER LAS SEGUNDAS DERIVADAS (M_i)")
        print("Matriz ampliada inicial [A | b]:")
        print(formatear_matriz(a))

    for k in range(n):
        pivote = max(range(k, n), key=lambda i: abs(a[i][k]))
        if abs(a[pivote][k]) <= 1e-15:
            raise ValueError("El sistema resultó singular: pivote nulo.")
        if mostrar_pasos:
            print(f"\nEtapa {k + 1} (columna {k + 1}: {variables[k]}):")
        if pivote != k:
            a[k], a[pivote] = a[pivote], a[k]
            intercambios += 1
            if mostrar_pasos:
                print(f"  Intercambio de filas: F{k + 1} <-> F{pivote + 1}")
                print(formatear_matriz(a))
        if mostrar_pasos:
            print(f"  Pivote: {formato(a[k][k])}")

        hubo_operacion = False
        for i in range(k + 1, n):
            if abs(a[i][k]) <= 1e-15:
                continue
            factor = a[i][k] / a[k][k]
            operaciones += 1
            hubo_operacion = True
            if mostrar_pasos:
                print(
                    f"  Operación {operaciones}: m = {formato(a[i][k])} / {formato(a[k][k])} = {formato(factor)}; "
                    f"F{i + 1} <- F{i + 1} - ({formato(factor)})*F{k + 1}"
                )
            a[i][k] = 0.0
            for j in range(k + 1, n + 1):
                a[i][j] -= factor * a[k][j]
        if mostrar_pasos:
            if hubo_operacion:
                print(formatear_matriz(a))
            else:
                print("  No requiere eliminaciones en esta columna.")

    if mostrar_pasos:
        print("\nMatriz triangular superior [U | b']:")
        print(formatear_matriz(a))
        print("\n5. SUSTITUCIÓN HACIA ATRÁS")

    solucion = [0.0] * n
    for i in range(n - 1, -1, -1):
        suma = sum(a[i][j] * solucion[j] for j in range(i + 1, n))
        solucion[i] = normalizar_cero((a[i][-1] - suma) / a[i][i])
        if mostrar_pasos:
            terminos = " + ".join(
                f"({formato(a[i][j])})*({formato(solucion[j])})"
                for j in range(i + 1, n)
                if abs(a[i][j]) > TOLERANCIA_CERO
            )
            if terminos:
                print(
                    f"  {variables[i]} = [{formato(a[i][-1])} - ({terminos})] / {formato(a[i][i])} "
                    f"= {formato(solucion[i])}"
                )
            else:
                print(f"  {variables[i]} = {formato(a[i][-1])} / {formato(a[i][i])} = {formato(solucion[i])}")

    return {
        "solucion": solucion,
        "matriz_escalonada": a,
        "operaciones": operaciones,
        "intercambios": intercambios,
    }


def mostrar_planteo_sistema(sistema: dict) -> None:
    puntos = sistema["puntos"]
    hs = sistema["hs"]
    pendientes = sistema["pendientes"]
    m = len(hs)

    filas_entrada = []
    for i, (x, y) in enumerate(puntos):
        h_str = formato(hs[i]) if i < m else "-"
        pend_str = formato(pendientes[i]) if i < m else "-"
        filas_entrada.append([str(i), formato(x), formato(y), h_str, pend_str])

    imprimir_tabla(
        "1. TABLA DE ENTRADA ORDENADA POR x (CON ANCHOS DE INTERVALO h_i)",
        ["i", "x_i", "f(x_i)", "h_i = x_{i+1}-x_i", "(f_{i+1}-f_i)/h_i"],
        filas_entrada,
        [">", ">", ">", ">", ">"],
    )

    h_min, h_max = min(hs), max(hs)
    equiespaciada = (h_max - h_min) <= 1e-11 * max(1.0, h_max)
    if equiespaciada:
        print(f"Nota: los nodos de entrada resultaron equiespaciados (h_i = {formato(h_min)}).")
    else:
        print(
            f"Los valores de x de entrada NO son equiespaciados "
            f"(h_min = {formato(h_min)}, h_max = {formato(h_max)})."
        )

    print("\n2. PLANTEO DEL SPLINE CÚBICO POR MOMENTOS (M_i = S''(x_i))")
    print("En cada subintervalo [x_i, x_{i+1}] de longitud h_i = x_{i+1} - x_i:")
    print("  S_i(x) = A_i*(x - x_i)^3 + B_i*(x - x_i)^2 + C_i*(x - x_i) + D_i")
    print("donde:")
    print("  D_i = f(x_i),  B_i = M_i / 2,  A_i = (M_{i+1} - M_i) / (6*h_i),")
    print("  C_i = (f(x_{i+1}) - f(x_i))/h_i - h_i*(2*M_i + M_{i+1})/6")
    print("\nEcuación de continuidad de S'(x) en cada nodo interior i = 1, ..., n-1:")
    print("  h_{i-1}*M_{i-1} + 2*(h_{i-1} + h_i)*M_i + h_i*M_{i+1} = 6*[(f_{i+1}-f_i)/h_i - (f_i-f_{i-1})/h_{i-1}]")

    print("\n3. ARMADO DEL SISTEMA LINEAL A*M = b")
    for idx, ec in enumerate(sistema["ecuaciones"], start=1):
        print(f"  E{idx}. {ec}")


def mostrar_tramos_y_verificacion(resultado: dict) -> None:
    tramos: list[TramoCubico] = resultado["tramos"]
    momentos: list[float] = resultado["momentos"]
    puntos: list[tuple[float, float]] = resultado["sistema"]["puntos"]
    hs: list[float] = resultado["sistema"]["hs"]
    pendientes: list[float] = resultado["sistema"]["pendientes"]

    print("\n6. CÁLCULO PASO A PASO DE LOS COEFICIENTES DE CADA TRAMO")
    print("Momentos obtenidos: " + ", ".join(f"M_{i} = {formato(v)}" for i, v in enumerate(momentos)))

    for t in tramos:
        i = t.indice
        y0, y1 = puntos[i][1], puntos[i + 1][1]
        m0, m1 = momentos[i], momentos[i + 1]
        print(f"\nTramo {i} en [{formato(t.x0)}, {formato(t.x1)}] (h_{i} = {formato(hs[i])}):")
        print(f"  D_{i} = f(x_{i}) = {formato(t.D)}")
        print(f"  B_{i} = M_{i} / 2 = {formato(m0)} / 2 = {formato(t.B)}")
        print(
            f"  A_{i} = (M_{i + 1} - M_{i}) / (6*h_{i}) = "
            f"({formato(m1)} - {formato(m0)}) / (6*{formato(t.h)}) = {formato(t.A)}"
        )
        print(
            f"  C_{i} = (f_{i + 1}-f_{i})/h_{i} - h_{i}*(2*M_{i} + M_{i + 1})/6 = "
            f"{formato(pendientes[i])} - {formato(t.h)}*(2*{formato(m0)} + {formato(m1)})/6 = {formato(t.C)}"
        )
        print(f"  Forma local:     S_{i}(x) = {t.ecuacion_local()}")
        print(f"  Forma expandida: S_{i}(x) = {t.ecuacion_expandida()}")

    print("\n7. FUNCIÓN SPLINE CÚBICO POR INTERVALOS")
    for i, t in enumerate(tramos):
        signo = "<=" if i == len(tramos) - 1 else "<"
        print(f"  S_{i}(x) = {t.ecuacion_expandida()}    si {formato(t.x0)} <= x {signo} {formato(t.x1)}")

    print("\n8. VERIFICACIÓN DE INTERPOLACIÓN Y CONTINUIDAD")
    max_err_interp = max(
        max(abs(t.evaluar(puntos[t.indice][0]) - puntos[t.indice][1]),
            abs(t.evaluar(puntos[t.indice + 1][0]) - puntos[t.indice + 1][1]))
        for t in tramos
    )
    max_salto_d1 = max(
        (abs(tramos[i].derivada(tramos[i].x1) - tramos[i + 1].derivada(tramos[i].x1))
         for i in range(len(tramos) - 1)),
        default=0.0,
    )
    max_salto_d2 = max(
        (abs(tramos[i].segunda_derivada(tramos[i].x1) - tramos[i + 1].segunda_derivada(tramos[i].x1))
         for i in range(len(tramos) - 1)),
        default=0.0,
    )
    print(f"  Error máximo de interpolación en los nodos: {formato(normalizar_cero(max_err_interp))}")
    print(f"  Salto máximo de S'(x) en nodos internos:    {formato(normalizar_cero(max_salto_d1))}")
    print(f"  Salto máximo de S''(x) en nodos internos:   {formato(normalizar_cero(max_salto_d2))}")
    print(f"  Residuo máximo del sistema |A*M - b|:       {formato(normalizar_cero(resultado['residuo_maximo']))}")


def construir_spline_cubico(
    puntos: Sequence[tuple[float, float]],
    condicion_inicial: tuple[int, float] = (2, 0.0),
    condicion_final: tuple[int, float] = (2, 0.0),
    mostrar_pasos: bool = True,
) -> dict:
    """Construye el spline cúbico paso a paso a partir de una tabla ordenada."""
    ordenados = sorted((numero(x, "x"), numero(y, "f(x)")) for x, y in puntos)
    if len(ordenados) < 2:
        raise ValueError("Se necesitan al menos 2 puntos.")
    if any(b[0] - a[0] <= 0.0 for a, b in zip(ordenados, ordenados[1:])):
        raise ValueError("Las abscisas x deben ser distintas.")

    sistema = construir_sistema_momentos(ordenados, condicion_inicial, condicion_final)
    if mostrar_pasos:
        mostrar_planteo_sistema(sistema)

    gauss = eliminacion_gaussiana_pasos(
        sistema["matriz"], sistema["variables"], mostrar_pasos=mostrar_pasos
    )
    momentos = gauss["solucion"]

    tramos = [
        TramoCubico.desde_momentos(
            i,
            ordenados[i][0],
            ordenados[i][1],
            ordenados[i + 1][0],
            ordenados[i + 1][1],
            momentos[i],
            momentos[i + 1],
        )
        for i in range(len(ordenados) - 1)
    ]

    residuos = [
        abs(sum(coef * val for coef, val in zip(fila[:-1], momentos)) - fila[-1])
        for fila in sistema["matriz"]
    ]
    resultado = {
        "sistema": sistema,
        "gauss": gauss,
        "momentos": momentos,
        "tramos": tramos,
        "residuo_maximo": max(residuos),
    }
    if mostrar_pasos:
        mostrar_tramos_y_verificacion(resultado)
    return resultado


def evaluar_spline(tramos: Sequence[TramoCubico], x: float) -> tuple[int, float]:
    """Evalúa S(x) en el tramo correspondiente dentro de [x_0, x_n]."""
    if not tramos:
        raise ValueError("No hay tramos para evaluar.")
    x = numero(x, "x")
    x_min, x_max = tramos[0].x0, tramos[-1].x1
    tol = TOLERANCIA_MALLA * max(1.0, x_max - x_min)
    if x < x_min - tol or x > x_max + tol:
        raise ValueError(
            f"x = {formato(x)} está fuera del dominio [{formato(x_min)}, {formato(x_max)}]. "
            "No se realiza extrapolación."
        )
    if x <= x_min:
        return 0, tramos[0].evaluar(x_min)
    if x >= x_max:
        return len(tramos) - 1, tramos[-1].evaluar(x_max)
    for i, t in enumerate(tramos):
        if x < t.x1 or i == len(tramos) - 1:
            return i, t.evaluar(x)
    return len(tramos) - 1, tramos[-1].evaluar(x_max)


def generar_malla_equiespaciada(
    x_inicio: float,
    x_fin: float,
    h: float,
    nodos_x: Sequence[float] = (),
    max_puntos: int = MAX_PUNTOS_TABLA,
) -> dict:
    """Genera puntos equiespaciados x_k = x_inicio + k*h dentro de [x_inicio, x_fin]."""
    x_inicio = numero(x_inicio, "x_inicio")
    x_fin = numero(x_fin, "x_fin")
    h = numero(h, "h")
    if h <= 0.0:
        raise ValueError("El paso h debe ser estrictamente positivo.")
    if x_fin < x_inicio:
        raise ValueError("x_fin debe ser mayor o igual que x_inicio.")

    span = x_fin - x_inicio
    tol = TOLERANCIA_MALLA * max(1.0, abs(x_inicio), abs(x_fin), h)
    xs: list[float] = []
    k = 0
    alcanzo_fin = False

    while True:
        xk = x_inicio + k * h
        if abs(xk - x_fin) <= tol:
            xs.append(x_fin)
            alcanzo_fin = True
            break
        if xk > x_fin + tol:
            break
        # Ajusta al nodo de entrada si coincide dentro de la tolerancia numérica.
        for xn in nodos_x:
            if abs(xk - xn) <= tol:
                xk = xn
                break
        xs.append(xk)
        k += 1
        if len(xs) > max_puntos:
            raise ValueError(
                f"La malla supera el límite de {max_puntos} puntos; aumente el paso h."
            )
    return {
        "xs": xs,
        "x_inicio": x_inicio,
        "x_fin": x_fin,
        "h": h,
        "alcanzo_fin": alcanzo_fin,
        "es_multiplo_exacto": alcanzo_fin or span == 0.0,
    }


def _buscar_en_tabla(
    x: float,
    puntos_tabla: Sequence[tuple[float, float]] | None,
    tol: float,
) -> float | None:
    if not puntos_tabla:
        return None
    for xn, yn in puntos_tabla:
        if abs(x - xn) <= tol:
            return yn
    return None


def derivadas_diferencias_finitas(
    xs: Sequence[float], valores: Sequence[float],
) -> list[dict]:
    """Usa diferencias unilaterales O(h) en bordes y centradas O(h^2) en interiores."""
    if len(xs) != len(valores) or len(xs) < 2:
        raise ValueError("Se requieren al menos 2 pares (x, f(x)) de igual longitud.")

    x_vals = [numero(x, "x") for x in xs]
    f_vals = [numero(valor, "f(x)") for valor in valores]
    if any(x_vals[i] >= x_vals[i + 1] for i in range(len(x_vals) - 1)):
        raise ValueError("Los valores de x deben estar estrictamente crecientes.")

    h = x_vals[1] - x_vals[0]
    tolerancia = TOLERANCIA_MALLA * max(1.0, abs(h), abs(x_vals[-1] - x_vals[0]))
    if any(
        not math.isclose(x_vals[i + 1] - x_vals[i], h, rel_tol=1e-9, abs_tol=tolerancia)
        for i in range(1, len(x_vals) - 1)
    ):
        raise ValueError("Los valores de x deben estar equiespaciados.")

    resultados = []
    for i, (x, valor) in enumerate(zip(x_vals, f_vals)):
        if i == 0:
            derivada = (f_vals[1] - f_vals[0]) / h
            operador, error_truncamiento = "adelante", "O(h)"
        elif i == len(x_vals) - 1:
            derivada = (f_vals[i] - f_vals[i - 1]) / h
            operador, error_truncamiento = "atrás", "O(h)"
        else:
            derivada = (f_vals[i + 1] - f_vals[i - 1]) / (2.0 * h)
            operador, error_truncamiento = "centrada", "O(h^2)"
        resultados.append(
            {
                "i": i,
                "x": x,
                "valor": valor,
                "derivada": numero(derivada, "Derivada aproximada"),
                "operador": operador,
                "error_truncamiento": error_truncamiento,
            }
        )
    return resultados


def generar_tabla_equiespaciada(
    tramos: Sequence[TramoCubico],
    h: float,
    *,
    funcion_exacta: Funcion | str | None = None,
    puntos_tabla: Sequence[tuple[float, float]] | None = None,
    x_inicio: float | None = None,
    x_fin: float | None = None,
    mostrar_pasos: bool = True,
) -> dict:
    """Evalúa el spline sobre una malla equiespaciada con paso h, comparando con f(x)."""
    if not tramos:
        raise ValueError("Primero debe construirse el spline.")
    fn_exacta = (
        parsear_funcion(funcion_exacta)
        if isinstance(funcion_exacta, str)
        else funcion_exacta
    )

    dom_ini, dom_fin = tramos[0].x0, tramos[-1].x1
    tol_dom = TOLERANCIA_MALLA * max(1.0, dom_fin - dom_ini)
    ini = dom_ini if x_inicio is None else numero(x_inicio, "x_inicio")
    fin = dom_fin if x_fin is None else numero(x_fin, "x_fin")
    if ini < dom_ini - tol_dom or fin > dom_fin + tol_dom:
        raise ValueError(
            f"El rango [{formato(ini)}, {formato(fin)}] excede el dominio del spline "
            f"[{formato(dom_ini)}, {formato(dom_fin)}]. No se extrapola."
        )
    if abs(ini - dom_ini) <= tol_dom:
        ini = dom_ini
    if abs(fin - dom_fin) <= tol_dom:
        fin = dom_fin

    nodos_x = [t.x0 for t in tramos] + [tramos[-1].x1]
    malla_info = generar_malla_equiespaciada(ini, fin, h, nodos_x=nodos_x)
    xs = malla_info["xs"]

    if mostrar_pasos:
        print("\n9. GENERACIÓN PASO A PASO DE LA TABLA EQUIESPACIADA")
        print(
            f"Intervalo: [{formato(ini)}, {formato(fin)}], paso h = {formato(malla_info['h'])}, "
            f"puntos generados = {len(xs)}"
        )
        if not malla_info["es_multiplo_exacto"]:
            print(
                f"Nota: ({formato(fin)} - {formato(ini)}) no es múltiplo exacto de h = {formato(malla_info['h'])}; "
                f"la tabla equiespaciada llega hasta x = {formato(xs[-1])}."
            )
        if fn_exacta is None:
            print(
                "Nota: no se proporcionó función exacta f(x); los valores exactos y errores "
                "solo están disponibles en los nodos que coinciden con la tabla original."
            )

    filas_resultado: list[dict] = []
    filas_impresion: list[list[str]] = []
    errores_abs_validos: list[tuple[float, float]] = []
    tol_nodo = TOLERANCIA_MALLA * max(1.0, dom_fin - dom_ini, malla_info["h"])

    for idx, x in enumerate(xs):
        tramo_idx, s_val = evaluar_spline(tramos, x)
        t = tramos[tramo_idx]
        dx = x - t.x0
        if fn_exacta is not None:
            exacto = evaluar_real(fn_exacta, (x,), "f")
        else:
            exacto = _buscar_en_tabla(x, puntos_tabla, tol_nodo)

        err = calcular_errores(s_val, exacto)
        err_verdadero = err["error_verdadero"]
        err_abs = err["error_exacto"]
        err_pct = err["error_porcentual"]

        if err_abs is not None:
            errores_abs_validos.append((x, err_abs))

        if mostrar_pasos:
            msg_exacto = (
                f" | f(x) = {formato(exacto, 10)}, |e| = {formato(normalizar_cero(err_abs), 8)}"
                if exacto is not None and err_abs is not None
                else " | f(x) = N/D"
            )
            print(
                f"  k={idx}: x={formato(x)} -> Tramo {tramo_idx} [{formato(t.x0)}, {formato(t.x1)}], "
                f"dx = x - x_{tramo_idx} = {formato(dx)} -> S_{tramo_idx}({formato(x)}) = {formato(s_val, 10)}"
                f"{msg_exacto}"
            )

        filas_resultado.append(
            {
                "i": idx,
                "tramo": tramo_idx,
                "x": x,
                "S": s_val,
                "exacto": exacto,
                "error_verdadero": err_verdadero,
                "error_absoluto": err_abs,
                "error_porcentual": err_pct,
            }
        )

        exacto_str = "N/D" if exacto is None else formato(exacto, 10)
        err_verd_str = (
            "N/D" if err_verdadero is None else formato(normalizar_cero(err_verdadero), 8)
        )
        err_abs_str = (
            "N/D" if err_abs is None else formato(normalizar_cero(err_abs), 8)
        )
        if exacto is None:
            err_pct_str = "N/D"
        elif err_pct is None:
            err_pct_str = "indefinido (f=0)"
        else:
            err_pct_str = f"{formato(normalizar_cero(err_pct), 6)} %"

        filas_impresion.append(
            [
                str(idx),
                f"S_{tramo_idx}",
                formato(x, 10),
                formato(s_val, 10),
                exacto_str,
                err_verd_str,
                err_abs_str,
                err_pct_str,
            ]
        )

    derivadas = derivadas_diferencias_finitas(
        xs, [fila["S"] for fila in filas_resultado]
    )
    tabla_derivadas = [
        {
            "i": fila["i"],
            "x": fila["x"],
            "S": fila["valor"],
            "derivada": fila["derivada"],
            "operador": fila["operador"],
            "error_truncamiento": fila["error_truncamiento"],
        }
        for fila in derivadas
    ]

    resumen = {
        "cantidad_evaluados": len(xs),
        "cantidad_con_exacto": len(errores_abs_validos),
        "error_maximo": None,
        "x_error_maximo": None,
        "mae": None,
        "rmse": None,
    }
    if errores_abs_validos:
        x_max_err, err_max = max(errores_abs_validos, key=lambda par: par[1])
        mae = sum(e for _, e in errores_abs_validos) / len(errores_abs_validos)
        rmse = math.sqrt(sum(e * e for _, e in errores_abs_validos) / len(errores_abs_validos))
        resumen.update(
            {
                "error_maximo": err_max,
                "x_error_maximo": x_max_err,
                "mae": mae,
                "rmse": rmse,
            }
        )

    if mostrar_pasos:
        imprimir_tabla(
            f"10. TABLA EQUIESPACIADA CON SPLINE CÚBICO (h = {formato(malla_info['h'])})",
            ["i", "Tramo", "x", "S(x)", "f(x) exacto", "Error (f - S)", "Error abs.", "Error rel. (%)"],
            filas_impresion,
            [">", "<", ">", ">", ">", ">", ">", ">"],
        )
        if errores_abs_validos:
            print(
                f"Resumen de error ({resumen['cantidad_con_exacto']} puntos con valor exacto):\n"
                f"  Error absoluto máximo: {formato(normalizar_cero(resumen['error_maximo']), 10)} "
                f"(en x = {formato(resumen['x_error_maximo'], 10)})\n"
                f"  Error absoluto medio (MAE): {formato(normalizar_cero(resumen['mae']), 10)}\n"
                f"  Raíz del error cuadrático medio (RMSE): {formato(normalizar_cero(resumen['rmse']), 10)}"
            )
        imprimir_tabla(
            "11. DERIVADAS DEL SPLINE POR DIFERENCIAS FINITAS",
            ["i", "x", "S(x)", "Operador", "S'_h(x)", "Error de truncamiento"],
            [
                [
                    str(fila["i"]),
                    formato(fila["x"], 10),
                    formato(fila["S"], 10),
                    fila["operador"],
                    formato(fila["derivada"], 10),
                    fila["error_truncamiento"],
                ]
                for fila in tabla_derivadas
            ],
            [">", ">", ">", "<", ">", "<"],
        )

    return {
        "malla": malla_info,
        "filas": filas_resultado,
        "tabla_derivadas": tabla_derivadas,
        "resumen": resumen,
    }


def resolver_spline_tabla(
    *,
    h: float,
    funcion: Funcion | str | None = None,
    x_nodos: Sequence[float] | None = None,
    puntos: Sequence[tuple[float, float]] | None = None,
    funcion_exacta: Funcion | str | None = None,
    condicion_inicial: tuple[int, float] = (2, 0.0),
    condicion_final: tuple[int, float] = (2, 0.0),
    x_inicio: float | None = None,
    x_fin: float | None = None,
    mostrar_pasos: bool = True,
) -> dict:
    """Flujo completo: arma tabla de entrada, resuelve el spline y genera tabla equiespaciada."""
    tabla_entrada, fn_exacta = preparar_tabla_entrada(
        funcion=funcion,
        x_nodos=x_nodos,
        puntos=puntos,
        funcion_exacta=funcion_exacta,
    )
    spline = construir_spline_cubico(
        tabla_entrada,
        condicion_inicial=condicion_inicial,
        condicion_final=condicion_final,
        mostrar_pasos=mostrar_pasos,
    )
    tabla_salida = generar_tabla_equiespaciada(
        spline["tramos"],
        h,
        funcion_exacta=fn_exacta,
        puntos_tabla=tabla_entrada,
        x_inicio=x_inicio,
        x_fin=x_fin,
        mostrar_pasos=mostrar_pasos,
    )
    return {
        "tabla_entrada": tabla_entrada,
        "spline": spline,
        "tabla_equiespaciada": tabla_salida,
    }


def _leer_nodos_x() -> list[float]:
    print("\nIngrese los nodos x (no equiespaciados).")
    print("Puede ingresar todos los valores en una línea separados por espacios o ';',")
    print("o escribir la cantidad de puntos (entero >= 2) para ingresarlos uno por uno.")
    print("Ejemplos: 0 0.25 0.9 1.7 2.5   |   0; pi/6; pi/3; pi/2")

    while True:
        entrada = input("Nodos x o cantidad: ").strip()
        if not entrada:
            print("Error: ingrese los nodos x o la cantidad de puntos.")
            continue

        partes = [p.strip() for p in entrada.split(";") if p.strip()] if ";" in entrada else entrada.split()
        if len(partes) == 1:
            try:
                cantidad = int(partes[0])
                entero(cantidad, "Cantidad de puntos", 2)
            except ValueError:
                print("Error: ingrese al menos 2 nodos x o un entero >= 2.")
                continue

            xs: list[float] = []
            for i in range(cantidad):
                while True:
                    try:
                        val = parsear_valor_real(input(f"  x_{i}: "))
                        if any(abs(val - previo) == 0.0 for previo in xs):
                            raise ValueError(f"x = {formato(val)} ya fue ingresado.")
                        xs.append(val)
                        break
                    except ValueError as error:
                        print(f"Error: {error}")
            return xs

        try:
            xs = [parsear_valor_real(p) for p in partes]
            if len(xs) < 2:
                raise ValueError("Se necesitan al menos 2 nodos x.")
            if len(set(xs)) != len(xs):
                raise ValueError("Todos los valores de x deben ser distintos.")
            return xs
        except ValueError as error:
            print(f"Error: {error}")


def _leer_tabla_manual() -> list[tuple[float, float]]:
    cantidad = leer_entero("\nCantidad de puntos (n >= 2): ", 2)
    print("Ingrese cada punto como 'x y' o 'x; y' (los valores de x no necesitan ser equiespaciados).")
    print("Ejemplos: 0.2 1.2214 | 1/2; 1,6487 | pi/4 0.7071")
    puntos: list[tuple[float, float]] = []
    abscisas: set[float] = set()
    for i in range(cantidad):
        while True:
            entrada = input(f"Punto {i}: ").strip()
            partes = (
                [p.strip() for p in entrada.split(";")]
                if ";" in entrada
                else entrada.split()
            )
            try:
                if len(partes) != 2:
                    raise ValueError("Ingrese exactamente dos valores: x e y.")
                x = parsear_valor_real(partes[0])
                y = parsear_valor_real(partes[1])
                if x in abscisas:
                    raise ValueError(f"x = {formato(x)} ya fue ingresado.")
                puntos.append((x, y))
                abscisas.add(x)
                break
            except ValueError as error:
                print(f"Error: {error}")
    return puntos


def _leer_condiciones_borde(
    x_inicial: float, x_final: float
) -> tuple[tuple[int, float], tuple[int, float]]:
    print("\nCONDICIONES DE BORDE")
    print("Presione Enter para usar spline cúbico natural: S''(x_0) = 0 y S''(x_n) = 0.")
    usar_personalizadas = elegir("¿Configurar derivadas de borde? [s/n, Enter = n]: ", ("s", "si", "sí", "n", "no"), "n")
    if usar_personalizadas in {"n", "no"}:
        return (2, 0.0), (2, 0.0)

    condiciones = []
    for nombre, x in [("inicial", x_inicial), ("final", x_final)]:
        print(f"\nExtremo {nombre} (x = {formato(x)}):")
        orden = int(elegir("  Orden de derivada [1 o 2, Enter = 2]: ", ("1", "2"), "2"))
        primas = "'" * orden
        while True:
            texto = input(f"  Valor de S{primas}({formato(x)}) [Enter = 0]: ").strip() or "0"
            try:
                condiciones.append((orden, parsear_valor_real(texto)))
                break
            except ValueError as error:
                print(f"Error: {error}")
    return condiciones[0], condiciones[1]


def main() -> None:
    print("=== SPLINE CÚBICO CON TABLA EQUIESPACIADA Y ANÁLISIS DE ERROR ===")
    try:
        print("\nModos de entrada:")
        print("  1) Ingresar función f(x) y nodos x (no equiespaciados)")
        print("  2) Ingresar tabla x | f(x) manualmente (+ función f(x) opcional)")
        modo = elegir("Seleccione modo [1/2, Enter = 1]: ", ("1", "2"), "1")

        if modo == "1":
            fn = leer_expresion("\nIngrese f(x) (ej. exp(x), sin(x), 1/(1+25*x^2)): ", ("x",))
            assert fn is not None
            while True:
                xs = _leer_nodos_x()
                try:
                    tabla_entrada, fn_exacta = preparar_tabla_entrada(funcion=fn, x_nodos=xs)
                    break
                except ValueError as error:
                    print(f"Error al evaluar f(x) en los nodos: {error}")
        else:
            puntos = _leer_tabla_manual()
            fn_opt = leer_expresion(
                "\nFunción exacta f(x) para calcular valores exactos y error (opcional, Enter para omitir): ",
                ("x",),
                opcional=True,
            )
            tabla_entrada, fn_exacta = preparar_tabla_entrada(
                puntos=puntos, funcion_exacta=fn_opt
            )

        x_min, x_max = tabla_entrada[0][0], tabla_entrada[-1][0]
        cond_ini, cond_fin = _leer_condiciones_borde(x_min, x_max)

        print(f"\nDominio del spline: [{formato(x_min)}, {formato(x_max)}]")
        while True:
            try:
                h = parsear_valor_real(input("Paso h para la tabla equiespaciada: "))
                if h <= 0.0:
                    raise ValueError("El paso h debe ser mayor que cero.")
                break
            except ValueError as error:
                print(f"Error: {error}")

        while True:
            ini_txt = input(f"x inicial de la tabla [Enter = {formato(x_min)}]: ").strip()
            fin_txt = input(f"x final de la tabla [Enter = {formato(x_max)}]: ").strip()
            try:
                x_ini = x_min if not ini_txt else parsear_valor_real(ini_txt)
                x_fin = x_max if not fin_txt else parsear_valor_real(fin_txt)
                tol_dom = TOLERANCIA_MALLA * max(1.0, x_max - x_min)
                if x_ini < x_min - tol_dom or x_fin > x_max + tol_dom:
                    raise ValueError("El rango debe estar contenido en el dominio del spline.")
                if x_fin < x_ini:
                    raise ValueError("x final debe ser mayor o igual que x inicial.")
                break
            except ValueError as error:
                print(f"Error: {error}")

        spline = construir_spline_cubico(
            tabla_entrada,
            condicion_inicial=cond_ini,
            condicion_final=cond_fin,
            mostrar_pasos=True,
        )
        generar_tabla_equiespaciada(
            spline["tramos"],
            h,
            funcion_exacta=fn_exacta,
            puntos_tabla=tabla_entrada,
            x_inicio=x_ini,
            x_fin=x_fin,
            mostrar_pasos=True,
        )
    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")
    except ValueError as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    main()
