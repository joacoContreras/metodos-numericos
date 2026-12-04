"""Método numérico de Regresión Lineal Simple por Mínimos Cuadrados.

A partir de una tabla de n >= 2 puntos (x_i, y_i) con al menos dos abscisas
x_i distintas, ajusta la recta:
    y_hat(x) = a_0 + a_1*x

Muestra paso a paso:
- El planteo de mínimos cuadrados (minimización de S_r y derivadas parciales)
- La tabla de cálculos auxiliares (x_i, y_i, x_i^2, x_i*y_i) y sus sumatorias
- Las ecuaciones normales y el cálculo detallado de a_1 (pendiente) y a_0
  (ordenada al origen), además de la solución racional exacta cuando los datos
  ingresados son racionales
- La recta ajustada resultante, la tabla de residuos y las métricas de bondad
  del ajuste (S_t, S_r, S_{y/x}, ECM, RMSE, R^2 y r)
- Una opción interactiva para evaluar y_hat(x) en cualquier valor de x
"""

from __future__ import annotations

import ast
from fractions import Fraction
import math
import operator


_TOLERANCIA = 1e-12

_CONSTANTES_PERMITIDAS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_FUNCIONES_PERMITIDAS: dict[str, object] = {
    "sqrt": math.sqrt,
    "raiz": math.sqrt,
    "sin": math.sin,
    "sen": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "tg": math.tan,
    "exp": math.exp,
    "ln": math.log,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
}

_OPERADORES_BINARIOS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_OPERADORES_UNARIOS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def normalizar_cero(valor: float, tol: float = 1e-14) -> float:
    """Evita mostrar -0.0 o residuos numéricos menores a tol."""
    return 0.0 if abs(valor) < tol else valor


def _evaluar_ast_seguro(nodo: ast.AST) -> float:
    """Evalúa de forma segura una expresión numérica parseada con ast."""
    if isinstance(nodo, ast.Expression):
        return _evaluar_ast_seguro(nodo.body)
    if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
        return float(nodo.value)
    if isinstance(nodo, ast.Name):
        if nodo.id in _CONSTANTES_PERMITIDAS:
            return _CONSTANTES_PERMITIDAS[nodo.id]
        raise ValueError(f"Identificador no reconocido: '{nodo.id}'.")
    if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in _OPERADORES_UNARIOS:
        return float(_OPERADORES_UNARIOS[type(nodo.op)](_evaluar_ast_seguro(nodo.operand)))
    if isinstance(nodo, ast.BinOp) and type(nodo.op) in _OPERADORES_BINARIOS:
        izq = _evaluar_ast_seguro(nodo.left)
        der = _evaluar_ast_seguro(nodo.right)
        return float(_OPERADORES_BINARIOS[type(nodo.op)](izq, der))
    if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name):
        nombre_fn = nodo.func.id
        if nombre_fn not in _FUNCIONES_PERMITIDAS or nodo.keywords:
            raise ValueError(f"Función no permitida o sintaxis inválida: '{nombre_fn}'.")
        if len(nodo.args) != 1:
            raise ValueError(f"La función '{nombre_fn}' espera exactamente 1 argumento.")
        arg = _evaluar_ast_seguro(nodo.args[0])
        fn = _FUNCIONES_PERMITIDAS[nombre_fn]
        return float(fn(arg))  # type: ignore[operator]
    raise ValueError("Expresión numérica no válida.")


def parsear_numero(texto: str) -> tuple[Fraction | None, float]:
    """Convierte un texto numérico (entero, decimal, fracción o expr) en (Fraction|None, float)."""
    limpio = texto.strip().replace(",", ".")
    if not limpio:
        raise ValueError("Valor vacío.")

    try:
        frac = Fraction(limpio)
        return frac, float(frac)
    except ValueError:
        pass

    expr_texto = limpio.replace("^", "**")
    try:
        arbol = ast.parse(expr_texto, mode="eval")
        val = _evaluar_ast_seguro(arbol)
    except Exception as err:
        raise ValueError(f"No se pudo interpretar '{texto}': {err}") from err

    if not math.isfinite(val):
        raise ValueError(f"El valor '{texto}' no es un número finito.")
    return None, val


def formatear_numero(valor: float, decimales: int = 6) -> str:
    """Formatea un float de manera compacta evitando ceros innecesarios."""
    val = normalizar_cero(valor)
    if val == int(val) and abs(val) < 1e12:
        return str(int(val))
    texto = f"{val:.{decimales}f}".rstrip("0").rstrip(".")
    return "0" if texto in {"", "-0"} else texto


def formatear_fraccion(frac: Fraction) -> str:
    """Formatea una fracción como entero o 'p/q'."""
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def formatear_matriz(matriz: list[list[float]], decimales: int = 4) -> str:
    """Devuelve una representación alineada de la matriz ampliada [A | b]."""
    if not matriz:
        return "[]"

    n_cols = len(matriz[0])
    textos = [
        [f"{normalizar_cero(val):.{decimales}f}" for val in fila]
        for fila in matriz
    ]
    anchos = [
        max(len(textos[i][j]) for i in range(len(matriz)))
        for j in range(n_cols)
    ]

    lineas = []
    for fila_txt in textos:
        izq = "  ".join(fila_txt[j].rjust(anchos[j]) for j in range(n_cols - 1))
        der = fila_txt[-1].rjust(anchos[-1])
        lineas.append(f"[ {izq} | {der} ]")
    return "\n".join(lineas)


def validar_puntos(
    puntos: list[tuple[float, float]], tol: float = _TOLERANCIA
) -> None:
    """Verifica n >= 2 y que existan al menos dos abscisas x_i distintas."""
    if len(puntos) < 2:
        raise ValueError("La regresión lineal requiere al menos 2 puntos.")

    for i, (xi, yi) in enumerate(puntos):
        if not (math.isfinite(xi) and math.isfinite(yi)):
            raise ValueError(f"El punto {i + 1} contiene valores no finitos.")

    x0 = puntos[0][0]
    if all(abs(xi - x0) <= tol for xi, _ in puntos):
        raise ValueError(
            "Todos los puntos tienen el mismo valor de x; "
            "no es posible ajustar una recta y(x) = a_0 + a_1*x."
        )


def formatear_recta(
    a0: float,
    a1: float,
    a0_exacto: Fraction | None = None,
    a1_exacto: Fraction | None = None,
    orden_descendente: bool = True,
    decimales: int = 6,
) -> str:
    """Formatea la recta ajustada y_hat(x) = a_1*x + a_0 (o a_0 + a_1*x)."""
    coefs = [a0, a1]
    exactos = [a0_exacto, a1_exacto] if (a0_exacto is not None and a1_exacto is not None) else None
    indices = [1, 0] if orden_descendente else [0, 1]
    partes: list[str] = []

    for k in indices:
        if exactos is not None:
            frac = exactos[k]
            if frac == 0:
                continue
            negativo = frac < 0
            frac_abs = abs(frac)
            if frac_abs.denominator == 1:
                mag_txt = str(frac_abs.numerator)
            else:
                mag_txt = f"({frac_abs.numerator}/{frac_abs.denominator})"
            es_uno = frac_abs == 1
        else:
            val = normalizar_cero(coefs[k])
            if abs(val) <= 1e-13:
                continue
            negativo = val < 0
            mag_txt = formatear_numero(abs(val), decimales=decimales)
            es_uno = abs(abs(val) - 1.0) <= 1e-12

        if k == 0:
            termino = mag_txt
        elif es_uno:
            termino = "x"
        elif exactos is not None and abs(exactos[k]).denominator != 1:
            termino = f"{mag_txt}*x"
        else:
            termino = f"{mag_txt}x"

        if not partes:
            partes.append(f"-{termino}" if negativo else termino)
        elif negativo:
            partes.append(f"- {termino}")
        else:
            partes.append(f"+ {termino}")

    return " ".join(partes) if partes else "0"


def ajustar_regresion_lineal(
    puntos: list[tuple[float, float]],
    puntos_exactos: list[tuple[Fraction, Fraction]] | None = None,
) -> dict:
    """Calcula la regresión lineal simple y_hat(x) = a_0 + a_1*x por mínimos cuadrados."""
    validar_puntos(puntos)
    n = len(puntos)

    filas_tabla: list[dict] = []
    sum_x = 0.0
    sum_y = 0.0
    sum_x2 = 0.0
    sum_xy = 0.0

    for idx, (xi, yi) in enumerate(puntos, start=1):
        x2 = normalizar_cero(xi * xi)
        xy = normalizar_cero(xi * yi)
        sum_x += xi
        sum_y += yi
        sum_x2 += x2
        sum_xy += xy
        filas_tabla.append(
            {
                "i": idx,
                "x": xi,
                "y": yi,
                "x2": x2,
                "xy": xy,
            }
        )

    sum_x = normalizar_cero(sum_x)
    sum_y = normalizar_cero(sum_y)
    sum_x2 = normalizar_cero(sum_x2)
    sum_xy = normalizar_cero(sum_xy)

    x_prom = normalizar_cero(sum_x / n)
    y_prom = normalizar_cero(sum_y / n)

    num_a1 = normalizar_cero(n * sum_xy - sum_x * sum_y)
    den_a1 = normalizar_cero(n * sum_x2 - sum_x * sum_x)
    if abs(den_a1) <= _TOLERANCIA:
        raise ValueError(
            "El denominador n*Σx^2 - (Σx)^2 es cero; los datos son colineales en x."
        )

    a1 = normalizar_cero(num_a1 / den_a1)
    a0 = normalizar_cero(y_prom - a1 * x_prom)

    a0_ex: Fraction | None = None
    a1_ex: Fraction | None = None
    if puntos_exactos is not None and len(puntos_exactos) == n:
        sx_f = sum(xf for xf, _ in puntos_exactos)
        sy_f = sum(yf for _, yf in puntos_exactos)
        sx2_f = sum(xf * xf for xf, _ in puntos_exactos)
        sxy_f = sum(xf * yf for xf, yf in puntos_exactos)
        den_f = n * sx2_f - sx_f * sx_f
        if den_f != 0:
            a1_ex = (n * sxy_f - sx_f * sy_f) / den_f
            a0_ex = (sy_f - a1_ex * sx_f) / n

    matriz_normal = [
        [float(n), sum_x, sum_y],
        [sum_x, sum_x2, sum_xy],
    ]

    filas_ajuste: list[dict] = []
    st = 0.0
    sr = 0.0
    for idx, (xi, yi) in enumerate(puntos, start=1):
        y_est = normalizar_cero(a0 + a1 * xi)
        residuo = normalizar_cero(yi - y_est)
        residuo2 = residuo ** 2
        desv_y2 = (yi - y_prom) ** 2
        sr += residuo2
        st += desv_y2
        filas_ajuste.append(
            {
                "i": idx,
                "x": xi,
                "y": yi,
                "y_est": y_est,
                "residuo": residuo,
                "residuo_cuad": residuo2,
                "desv_y_cuad": desv_y2,
            }
        )

    sr = normalizar_cero(sr)
    st = normalizar_cero(st)
    ecm = sr / n
    rmse = math.sqrt(ecm)
    error_estandar = math.sqrt(sr / (n - 2)) if n > 2 else None

    if st > _TOLERANCIA:
        r2: float | None = max(0.0, 1.0 - (sr / st))
        signo = 1.0 if a1 > 0 else (-1.0 if a1 < 0 else 0.0)
        r_pearson: float | None = signo * math.sqrt(r2)
    elif sr <= _TOLERANCIA:
        r2 = 1.0
        r_pearson = None
    else:
        r2 = None
        r_pearson = None

    return {
        "n": n,
        "puntos": puntos,
        "puntos_exactos": puntos_exactos,
        "tabla_auxiliar": filas_tabla,
        "sumatorias": {
            "sum_x": sum_x,
            "sum_y": sum_y,
            "sum_x2": sum_x2,
            "sum_xy": sum_xy,
            "x_prom": x_prom,
            "y_prom": y_prom,
        },
        "calculo_pendiente": {
            "numerador": num_a1,
            "denominador": den_a1,
        },
        "matriz_normal": matriz_normal,
        "a0": a0,
        "a1": a1,
        "a0_exacto": a0_ex,
        "a1_exacto": a1_ex,
        "recta_desc_str": formatear_recta(a0, a1, orden_descendente=True),
        "recta_asc_str": formatear_recta(a0, a1, orden_descendente=False),
        "recta_exacta_str": (
            formatear_recta(a0, a1, a0_ex, a1_ex, orden_descendente=True)
            if a0_ex is not None and a1_ex is not None
            else None
        ),
        "filas_ajuste": filas_ajuste,
        "metricas": {
            "st": st,
            "sr": sr,
            "ecm": ecm,
            "rmse": rmse,
            "error_estandar": error_estandar,
            "r2": r2,
            "r": r_pearson,
        },
    }


def evaluar_recta(
    resultado: dict,
    x_eval: float,
    x_exacto: Fraction | None = None,
) -> dict:
    """Evalúa la recta ajustada y_hat(x_eval) = a_0 + a_1*x_eval paso a paso."""
    a0 = resultado["a0"]
    a1 = resultado["a1"]
    a0_ex = resultado["a0_exacto"]
    a1_ex = resultado["a1_exacto"]

    termino_lineal = normalizar_cero(a1 * x_eval, tol=1e-15)
    y_est = normalizar_cero(a0 + termino_lineal, tol=1e-15)

    y_exacto: Fraction | None = None
    if a0_ex is not None and a1_ex is not None and x_exacto is not None:
        y_exacto = a0_ex + a1_ex * x_exacto

    return {
        "x": x_eval,
        "x_exacto": x_exacto,
        "a0": a0,
        "a1": a1,
        "termino_lineal": termino_lineal,
        "resultado": y_est,
        "resultado_exacto": y_exacto,
    }


def imprimir_resultados(resultado: dict, decimales: int = 4) -> None:
    """Imprime el paso a paso completo de la regresión lineal y sus métricas."""
    n = resultado["n"]
    sums = resultado["sumatorias"]
    calc = resultado["calculo_pendiente"]
    a0 = resultado["a0"]
    a1 = resultado["a1"]
    a0_ex = resultado["a0_exacto"]
    a1_ex = resultado["a1_exacto"]
    met = resultado["metricas"]

    print("\n" + "=" * 72)
    print("MÉTODO NUMÉRICO: REGRESIÓN LINEAL SIMPLE (MÍNIMOS CUADRADOS)")
    print("=" * 72)
    print(f"Cantidad de puntos : n = {n}")
    print("Modelo lineal      : y_hat(x) = a_0 + a_1*x")

    print("\n=== PASO 1: PLANTEO DE MÍNIMOS CUADRADOS ===")
    print(f"Suma de cuadrados de los residuos: S_r(a_0, a_1) = Σ_{{i=1}}^{{{n}}} [ y_i - (a_0 + a_1*x_i) ]^2")
    print("Igualando las derivadas parciales a cero:")
    print("  ∂S_r/∂a_0 = -2 * Σ (y_i - a_0 - a_1*x_i) = 0   =>   n*a_0 + (Σx_i)*a_1 = Σy_i")
    print("  ∂S_r/∂a_1 = -2 * Σ x_i*(y_i - a_0 - a_1*x_i) = 0 => (Σx_i)*a_0 + (Σx_i^2)*a_1 = Σx_i*y_i")

    print("\n=== PASO 2: TABLA DE CÁLCULOS AUXILIARES ===")
    cab = ["i", "x_i", "y_i", "x_i^2", "x_i*y_i"]
    filas_txt = [
        [
            str(f["i"]),
            f"{normalizar_cero(f['x']):.{decimales}f}",
            f"{normalizar_cero(f['y']):.{decimales}f}",
            f"{normalizar_cero(f['x2']):.{decimales}f}",
            f"{normalizar_cero(f['xy']):.{decimales}f}",
        ]
        for f in resultado["tabla_auxiliar"]
    ]
    fila_suma = [
        "Σ",
        f"{sums['sum_x']:.{decimales}f}",
        f"{sums['sum_y']:.{decimales}f}",
        f"{sums['sum_x2']:.{decimales}f}",
        f"{sums['sum_xy']:.{decimales}f}",
    ]
    anchos = [
        max(len(cab[j]), *(len(r[j]) for r in filas_txt), len(fila_suma[j]))
        for j in range(len(cab))
    ]
    fmt = lambda celdas: " | ".join(c.rjust(anchos[j]) for j, c in enumerate(celdas))
    sep = "-+-".join("-" * w for w in anchos)
    print(fmt(cab))
    print(sep)
    for r in filas_txt:
        print(fmt(r))
    print(sep)
    print(fmt(fila_suma))

    print(f"\nPromedios:")
    print(f"  x_prom = Σx_i / n = {formatear_numero(sums['sum_x'])} / {n} = {sums['x_prom']:.8g}")
    print(f"  y_prom = Σy_i / n = {formatear_numero(sums['sum_y'])} / {n} = {sums['y_prom']:.8g}")

    print("\n=== PASO 3: ECUACIONES NORMALES Y CÁLCULO DE PARÁMETROS ===")
    sx_txt = formatear_numero(sums["sum_x"])
    sy_txt = formatear_numero(sums["sum_y"])
    sx2_txt = formatear_numero(sums["sum_x2"])
    sxy_txt = formatear_numero(sums["sum_xy"])
    print(f"  (1) {n}*a_0 + ({sx_txt})*a_1 = {sy_txt}")
    print(f"  (2) ({sx_txt})*a_0 + ({sx2_txt})*a_1 = {sxy_txt}")
    print("\nMatriz ampliada [A | b] (incógnitas: a_0, a_1):")
    print(formatear_matriz(resultado["matriz_normal"], decimales=decimales))

    print("\nCálculo de la pendiente (a_1):")
    print("  a_1 = [ n*Σ(x_i*y_i) - (Σx_i)*(Σy_i) ] / [ n*Σ(x_i^2) - (Σx_i)^2 ]")
    print(
        f"  a_1 = [ {n}*({sxy_txt}) - ({sx_txt})*({sy_txt}) ] / "
        f"[ {n}*({sx2_txt}) - ({sx_txt})^2 ]"
    )
    print(
        f"  a_1 = {formatear_numero(calc['numerador'])} / "
        f"{formatear_numero(calc['denominador'])} = {a1:.10g}"
        + (f"  (exacto: {formatear_fraccion(a1_ex)})" if a1_ex is not None else "")
    )

    print("\nCálculo de la ordenada al origen (a_0):")
    print("  a_0 = y_prom - a_1 * x_prom")
    print(
        f"  a_0 = {sums['y_prom']:.8g} - ({a1:.8g}) * ({sums['x_prom']:.8g}) = {a0:.10g}"
        + (f"  (exacto: {formatear_fraccion(a0_ex)})" if a0_ex is not None else "")
    )

    print("\n" + "=" * 72)
    print("RESULTADO: RECTA DE REGRESIÓN LINEAL")
    print("=" * 72)
    print(f"Recta ajustada (a_1*x + a_0): y_hat(x) = {resultado['recta_desc_str']}")
    print(f"Recta ajustada (a_0 + a_1*x): y_hat(x) = {resultado['recta_asc_str']}")
    if (
        resultado["recta_exacta_str"] is not None
        and resultado["recta_exacta_str"] != resultado["recta_desc_str"]
    ):
        print(f"Recta ajustada (forma exacta): y_hat(x) = {resultado['recta_exacta_str']}")

    print("\n--- Comparación y residuos en los puntos dados ---")
    cab_c = ["i", "x_i", "y_i", "y_hat(x_i)", "e_i = y_i - y_hat", "e_i^2"]
    filas_c = [
        [
            str(f["i"]),
            formatear_numero(f["x"]),
            formatear_numero(f["y"]),
            f"{normalizar_cero(f['y_est']):.{decimales}f}",
            f"{normalizar_cero(f['residuo']):.{decimales}f}",
            f"{f['residuo_cuad']:.{decimales}f}",
        ]
        for f in resultado["filas_ajuste"]
    ]
    w = [max(len(cab_c[j]), *(len(r[j]) for r in filas_c)) for j in range(len(cab_c))]
    print(" | ".join(cab_c[j].rjust(w[j]) for j in range(len(cab_c))))
    print("-+-".join("-" * wi for wi in w))
    for r in filas_c:
        print(" | ".join(r[j].rjust(w[j]) for j in range(len(cab_c))))

    print("\n--- Métricas de bondad del ajuste y errores ---")
    print(f"  Suma total de cuadrados (S_t)      : {met['st']:.6e}")
    print(f"  Suma de cuadrados de residuos (S_r): {met['sr']:.6e}")
    if met["error_estandar"] is not None:
        print(f"  Error estándar del estimado (S_y/x): {met['error_estandar']:.6e}")
    else:
        print("  Error estándar del estimado (S_y/x): No definido (n = 2, ajuste exacto)")
    print(f"  Error cuadrático medio (ECM)       : {met['ecm']:.6e}")
    print(f"  Raíz del ECM (RMSE)                : {met['rmse']:.6e}")
    if met["r2"] is not None:
        print(f"  Coeficiente de determinación (R^2) : {met['r2']:.6f}")
    else:
        print("  Coeficiente de determinación (R^2) : Indefinido (S_t = 0)")
    if met["r"] is not None:
        print(f"  Coeficiente de correlación (r)     : {met['r']:.6f}")


def imprimir_evaluacion(ev: dict, valor_real: float | None = None) -> None:
    """Imprime paso a paso la evaluación de la recta ajustada y_hat(x)."""
    x_txt = formatear_numero(ev["x"])
    x_env = f"({x_txt})" if ev["x"] < 0 else x_txt
    a0_txt = formatear_numero(ev["a0"])
    a1_txt = formatear_numero(ev["a1"])

    print(f"\n--- Evaluación de y_hat({x_txt}) ---")
    print(f"Sustitución : y_hat({x_txt}) = ({a0_txt}) + ({a1_txt}) * {x_env}")
    print(f"Producto    : ({a1_txt}) * {x_env} = {ev['termino_lineal']:.10g}")
    print(f"Suma        : ({a0_txt}) + ({ev['termino_lineal']:.10g}) = {ev['resultado']:.10g}")

    if ev["resultado_exacto"] is not None:
        print(
            f"Resultado   : y_hat({x_txt}) = {ev['resultado']:.10g}  "
            f"(exacto: {formatear_fraccion(ev['resultado_exacto'])})"
        )
    else:
        print(f"Resultado   : y_hat({x_txt}) = {ev['resultado']:.10g}")

    if valor_real is not None:
        err_abs = abs(valor_real - ev["resultado"])
        if abs(valor_real) > _TOLERANCIA:
            err_pct = (err_abs / abs(valor_real)) * 100.0
            pct_str = f"{err_pct:.6e} %"
        else:
            pct_str = "Indefinido (valor real = 0)"
        print(f"Valor real f({x_txt}) : {valor_real:.10g}")
        print(f"Error absoluto        : {err_abs:.6e}")
        print(f"Error porcentual      : {pct_str}")


def _separar_par_punto(entrada: str) -> list[str]:
    """Separa un par 'x y' soportando espacios, ';' o ', '."""
    limpio = entrada.strip()
    if ";" in limpio:
        return [p.strip() for p in limpio.split(";") if p.strip()]
    por_espacios = limpio.split()
    if len(por_espacios) == 2:
        return por_espacios
    if "," in limpio:
        return [p.strip() for p in limpio.split(",") if p.strip()]
    return por_espacios


def leer_puntos() -> tuple[list[tuple[float, float]], list[tuple[Fraction, Fraction]] | None]:
    """Solicita al usuario los puntos (x_i, y_i) para la regresión lineal."""
    while True:
        try:
            n = int(input("Ingrese la cantidad de puntos (n >= 2): ").strip())
            if n < 2:
                print("Error: la regresión lineal requiere al menos 2 puntos.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número entero válido.")

    print(
        "\nIngrese cada punto 'x y' separado por espacio o ';' "
        "(ej: 1 2  |  1/2 3.5  |  pi/2 1)."
    )
    puntos: list[tuple[float, float]] = []
    puntos_exactos: list[tuple[Fraction, Fraction]] = []
    todos_exactos = True

    for i in range(n):
        while True:
            entrada = input(f"Punto {i + 1} (x_{i + 1} y_{i + 1}): ").strip()
            partes = _separar_par_punto(entrada)
            if len(partes) != 2:
                print(
                    f"Error: se esperaban 2 valores (x y) y se ingresaron {len(partes)}."
                )
                continue
            try:
                xf, x_val = parsear_numero(partes[0])
                yf, y_val = parsear_numero(partes[1])
                puntos.append((x_val, y_val))
                if xf is not None and yf is not None:
                    puntos_exactos.append((xf, yf))
                else:
                    todos_exactos = False
                break
            except ValueError as err:
                print(f"Error: {err}")

    return puntos, (puntos_exactos if todos_exactos else None)


def menu_evaluacion(resultado: dict) -> None:
    """Menú interactivo para evaluar la recta ajustada en distintos valores de x."""
    print("\n" + "=" * 72)
    print("EVALUACIÓN DE LA RECTA AJUSTADA")
    print("=" * 72)
    print(f"Recta obtenida: y_hat(x) = {resultado['recta_desc_str']}")

    while True:
        opcion = input(
            "\n¿Desea evaluar y_hat(x) en un punto? [s/n]: "
        ).strip().lower()
        if opcion in {"n", "no", "salir", ""}:
            break
        if opcion not in {"s", "si", "sí", "y", "yes"}:
            print("Por favor responda 's' para sí o 'n' para no.")
            continue

        while True:
            entrada_x = input("Ingrese el valor de x a evaluar: ").strip()
            try:
                x_frac, x_val = parsear_numero(entrada_x)
                break
            except ValueError as err:
                print(f"Error: {err}")

        valor_real: float | None = None
        while True:
            entrada_real = input(
                "Valor exacto f(x) para calcular error (opcional, Enter para omitir): "
            ).strip()
            if not entrada_real:
                break
            try:
                _, valor_real = parsear_numero(entrada_real)
                break
            except ValueError as err:
                print(f"Error: {err}")

        ev = evaluar_recta(resultado, x_val, x_exacto=x_frac)
        imprimir_evaluacion(ev, valor_real=valor_real)


def main() -> None:
    """Punto de entrada interactivo del programa."""
    print("=== MÉTODO NUMÉRICO: REGRESIÓN LINEAL (MÍNIMOS CUADRADOS) ===")
    puntos, puntos_exactos = leer_puntos()
    try:
        resultado = ajustar_regresion_lineal(puntos, puntos_exactos=puntos_exactos)
    except Exception as err:
        print(f"\nError al calcular la regresión lineal: {err}")
        return

    imprimir_resultados(resultado)
    menu_evaluacion(resultado)


if __name__ == "__main__":
    main()
