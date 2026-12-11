import math
from typing import Callable

"""
================================================================================
GUÍA RÁPIDA DE MODELOS LINEALIZABLES DE PARCIAL (FORMA: Y = a_0 + a_1 * X)
================================================================================
Para adaptar este código a cualquier modelo no lineal linealizable, solo tenés
que definir cómo se transforman X e Y, y cómo despejar los parámetros desde
la ordenada al origen (a_0) y la pendiente (a_1):

1) EXPONENCIAL:  y = alfa * e^(beta * x)
   - Linealización : ln(y) = ln(alfa) + beta * x
   - X = x         | Y = ln(y)
   - Parámetros    : alfa = exp(a_0)  |  beta = a_1

2) POTENCIAL:    y = alfa * x^(beta)
   - Linealización : ln(y) = ln(alfa) + beta * ln(x)
   - X = ln(x)     | Y = ln(y)
   - Parámetros    : alfa = exp(a_0)  |  beta = a_1

3) SATURACIÓN:   y = (alfa * x) / (beta + x)
   - Linealización : 1/y = (1/alfa) + (beta/alfa) * (1/x)
   - X = 1/x       | Y = 1/y
   - Parámetros    : alfa = 1 / a_0   |  beta = a_1 / a_0  (o beta = a_1 * alfa)

4) EXPONENCIAL EN x^2 (ej. Parcial IUA):  y = a * e^(x^2) + b
   - Linealización : y = b + a * (e^(x^2))
   - X = exp(x^2)  | Y = y
   - Parámetros    : a = a_1          |  b = a_0

5) LOGARÍTMICO:  y = a + b * ln(x)
   - Linealización : y = a + b * (ln(x))
   - X = ln(x)     | Y = y
   - Parámetros    : a = a_0          |  b = a_1

6) HIPERBÓLICO / INVERSO:  y = a + b / x
   - Linealización : y = a + b * (1/x)
   - X = 1/x       | Y = y
   - Parámetros    : a = a_0          |  b = a_1

7) CARGA DE CAPACITOR (con A conocida):  Q(t) = A * (1 - e^(-B * t))
   - Linealización : -ln(1 - Q/A) = B * t
   - X = t         | Y = -ln(1 - Q/A)
   - Parámetros    : B = a_1
================================================================================
"""


def regresion_linealizada(
    x_raw: list[float],
    y_raw: list[float],
    transformar_x: Callable[[float, float], float] = lambda x, y: x,
    transformar_y: Callable[[float, float], float] = lambda x, y: y,
    nombre_X: str = "X",
    nombre_Y: str = "Y",
    recuperar_parametros: Callable[[float, float], dict[str, float]] | None = None,
) -> dict:
    """
    Ajusta Y = a_0 + a_1 * X por mínimos cuadrados a partir de datos originales
    (x_raw, y_raw) y sus funciones de linealización X = g(x, y), Y = h(x, y).
    """
    n = len(x_raw)
    if n != len(y_raw) or n < 2:
        raise ValueError("x_raw e y_raw deben tener la misma longitud (n >= 2).")

    # 1. Transformación de variables
    X = [transformar_x(xi, yi) for xi, yi in zip(x_raw, y_raw)]
    Y = [transformar_y(xi, yi) for xi, yi in zip(x_raw, y_raw)]

    # 2. Sumatorias y promedios
    sum_X = sum(X)
    sum_Y = sum(Y)
    sum_X2 = sum(xi**2 for xi in X)
    sum_Y2 = sum(yi**2 for yi in Y)
    sum_XY = sum(xi * yi for xi, yi in zip(X, Y))

    X_prom = sum_X / n
    Y_prom = sum_Y / n

    # 3. Ecuaciones normales: Y_hat = a_0 + a_1 * X
    denom = n * sum_X2 - sum_X**2
    if math.isclose(denom, 0.0, abs_tol=1e-15):
        raise ValueError("Denominador nulo: todos los valores transformados X son iguales.")

    a1 = (n * sum_XY - sum_X * sum_Y) / denom
    a0 = Y_prom - a1 * X_prom

    # 4. Residuos y métricas de bondad del ajuste
    Y_hat = [a0 + a1 * xi for xi in X]
    residuos = [yi - yhi for yi, yhi in zip(Y, Y_hat)]

    St = sum((yi - Y_prom) ** 2 for yi in Y)
    Sr = sum(ei**2 for ei in residuos)
    syx = math.sqrt(Sr / (n - 2)) if n > 2 else 0.0
    R2 = (St - Sr) / St if St != 0 else 1.0

    denom_r = math.sqrt(denom * (n * sum_Y2 - sum_Y**2))
    r = (n * sum_XY - sum_X * sum_Y) / denom_r if denom_r != 0 else 0.0

    # --- SALIDA POR CONSOLA ---
    print("=" * 84)
    print("REGRESIÓN LINEAL SOBRE FUNCIÓN LINEALIZADA (MÍNIMOS CUADRADOS)")
    print("=" * 84)
    print(f"Cantidad de puntos : n = {n}")
    print(f"Modelo linealizado : {nombre_Y} = a_0 + a_1 * {nombre_X}\n")

    print("--- 1. TABLA DE DATOS TRANSFORMADOS Y SUMATORIAS ---")
    encabezado = (
        f"{'i':>2} | {'x_orig':>8} | {'y_orig':>8} | "
        f"{nombre_X:>10} | {nombre_Y:>10} | {nombre_X+'^2':>11} | "
        f"{nombre_X+'*'+nombre_Y:>11} | {nombre_Y+'^2':>11}"
    )
    print(encabezado)
    print("-" * len(encabezado))
    for i, (xo, yo, xi, yi) in enumerate(zip(x_raw, y_raw, X, Y), start=1):
        print(
            f"{i:2d} | {xo:8.4f} | {yo:8.4f} | "
            f"{xi:10.6f} | {yi:10.6f} | {xi**2:11.6f} | "
            f"{xi*yi:11.6f} | {yi**2:11.6f}"
        )
    print("-" * len(encabezado))
    print(
        f"{'Σ':>2} | {'':>8} | {'':>8} | "
        f"{sum_X:10.6f} | {sum_Y:10.6f} | {sum_X2:11.6f} | "
        f"{sum_XY:11.6f} | {sum_Y2:11.6f}"
    )
    print(f"\nPromedios: {nombre_X}_prom = {X_prom:.6f} | {nombre_Y}_prom = {Y_prom:.6f}\n")

    print("--- 2. ECUACIONES NORMALES Y PARÁMETROS LINEALES ---")
    print(f"  (1) {n}*a_0 + ({sum_X:.6f})*a_1 = {sum_Y:.6f}")
    print(f"  (2) ({sum_X:.6f})*a_0 + ({sum_X2:.6f})*a_1 = {sum_XY:.6f}")
    print(f"\n  Pendiente (a_1)          = {a1:.8f}")
    print(f"  Ordenada al origen (a_0) = {a0:.8f}")
    print(f"  Recta ajustada           : {nombre_Y}_hat = {a0:.6f} + {a1:.6f} * {nombre_X}\n")

    if recuperar_parametros is not None:
        params = recuperar_parametros(a0, a1)
        print("--- 3. PARÁMETROS DEL MODELO ORIGINAL ---")
        for clave, valor in params.items():
            print(f"  {clave} = {valor:.8f}")
        print()

    print("--- 4. RESIDUOS Y BONDAD DEL AJUSTE ---")
    print(f"{'i':>2} | {nombre_X:>10} | {nombre_Y:>10} | {nombre_Y+'_hat':>10} | {'e_i':>10} | {'e_i^2':>10}")
    print("-" * 66)
    for i, (xi, yi, yhi, ei) in enumerate(zip(X, Y, Y_hat, residuos), start=1):
        print(f"{i:2d} | {xi:10.6f} | {yi:10.6f} | {yhi:10.6f} | {ei:10.6f} | {ei**2:10.6f}")

    print(f"\n  Suma total de cuadrados (S_t)       : {St:.6f}")
    print(f"  Suma de cuadrados de residuos (S_r) : {Sr:.6f}")
    print(f"  Error estándar del estimado (S_y/x) : {syx:.6f}")
    print(f"  Coeficiente de determinación (R^2)  : {R2:.6f}")
    print(f"  Coeficiente de correlación (r)      : {r:.6f}")
    print("=" * 84)

    return {"a0": a0, "a1": a1, "r": r, "R2": R2, "St": St, "Sr": Sr, "syx": syx}


if __name__ == "__main__":
    # ==========================================================================
    # CASO ACTIVO: Problema 2c) del capacitor -> Q(t) = 6.5 * (1 - e^(-B * t))
    # ==========================================================================
    t_datos = [0, 1, 2, 3, 4, 5]
    Q_datos = [0.0, 2.1, 3.8, 5.1, 5.9, 6.3]
    A = 6.5

    regresion_linealizada(
        x_raw=t_datos,
        y_raw=Q_datos,
        transformar_x=lambda t, Q: t,
        transformar_y=lambda t, Q: -math.log(1.0 - Q / A),
        nombre_X="t",
        nombre_Y="Y",
        recuperar_parametros=lambda a0, a1: {"B": a1},
    )

    # ==========================================================================
    # PLANTILLAS LISTAS PARA COPIAR / DESCOMENTAR EN OTROS EJERCICIOS DE PARCIAL
    # ==========================================================================

    # --- PLANTILLA A: Modelo Exponencial  y = alfa * e^(beta * x) ---
    # regresion_linealizada(
    #     x_raw=x_datos,
    #     y_raw=y_datos,
    #     transformar_x=lambda x, y: x,
    #     transformar_y=lambda x, y: math.log(y),
    #     nombre_X="x",
    #     nombre_Y="ln(y)",
    #     recuperar_parametros=lambda a0, a1: {"alfa": math.exp(a0), "beta": a1},
    # )

    # --- PLANTILLA B: Modelo Potencial  y = alfa * x^(beta) ---
    # regresion_linealizada(
    #     x_raw=x_datos,
    #     y_raw=y_datos,
    #     transformar_x=lambda x, y: math.log(x),
    #     transformar_y=lambda x, y: math.log(y),
    #     nombre_X="ln(x)",
    #     nombre_Y="ln(y)",
    #     recuperar_parametros=lambda a0, a1: {"alfa": math.exp(a0), "beta": a1},
    # )

    # --- PLANTILLA C: Modelo de Saturación  y = (alfa * x) / (beta + x) ---
    # regresion_linealizada(
    #     x_raw=x_datos,
    #     y_raw=y_datos,
    #     transformar_x=lambda x, y: 1.0 / x,
    #     transformar_y=lambda x, y: 1.0 / y,
    #     nombre_X="1/x",
    #     nombre_Y="1/y",
    #     recuperar_parametros=lambda a0, a1: {"alfa": 1.0 / a0, "beta": a1 / a0},
    # )

    # --- PLANTILLA D: Modelo Exponencial en x^2  y = a * e^(x^2) + b ---
    # regresion_linealizada(
    #     x_raw=x_datos,
    #     y_raw=y_datos,
    #     transformar_x=lambda x, y: math.exp(x**2),
    #     transformar_y=lambda x, y: y,
    #     nombre_X="exp(x^2)",
    #     nombre_Y="y",
    #     recuperar_parametros=lambda a0, a1: {"a": a1, "b": a0},
    # )

    # --- PLANTILLA E: Modelo Logarítmico  y = a + b * ln(x) ---
    # regresion_linealizada(
    #     x_raw=x_datos,
    #     y_raw=y_datos,
    #     transformar_x=lambda x, y: math.log(x),
    #     transformar_y=lambda x, y: y,
    #     nombre_X="ln(x)",
    #     nombre_Y="y",
    #     recuperar_parametros=lambda a0, a1: {"a": a0, "b": a1},
    # )

    # --- PLANTILLA F: Modelo Hiperbólico / Inverso  y = a + b / x ---
    # regresion_linealizada(
    #     x_raw=x_datos,
    #     y_raw=y_datos,
    #     transformar_x=lambda x, y: 1.0 / x,
    #     transformar_y=lambda x, y: y,
    #     nombre_X="1/x",
    #     nombre_Y="y",
    #     recuperar_parametros=lambda a0, a1: {"a": a0, "b": a1},
    # )