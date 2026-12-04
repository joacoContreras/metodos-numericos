"""Método numérico de Regresión Polinomial por Mínimos Cuadrados.

A partir de una tabla de n puntos (x_i, y_i) y un grado m (1 <= m < n, con al
menos m + 1 abscisas x_i distintas), ajusta el polinomio:
    y_hat(x) = a_0 + a_1*x + a_2*x^2 + ... + a_m*x^m

Muestra paso a paso:
- El planteo de mínimos cuadrados (minimización de S_r y ecuaciones normales
  a partir de ∂S_r/∂a_k = 0)
- La tabla de cálculos auxiliares (potencias x_i^p y productos x_i^k*y_i) con
  sus sumatorias (Σ)
- El sistema de ecuaciones normales (forma simbólica, numérica y matriz [A | b])
- La resolución paso a paso por Eliminación Gaussiana con pivoteo parcial y
  sustitución hacia atrás (además de aritmética racional exacta con Fraction
  cuando los datos ingresados son racionales)
- El polinomio ajustado resultante, la tabla de residuos y las métricas de
  bondad del ajuste (S_t, S_r, S_{y/x}, ECM, RMSE, R^2 y r)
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


def _contar_x_distintos(puntos: list[tuple[float, float]], tol: float = _TOLERANCIA) -> int:
    """Cuenta la cantidad de abscisas x_i distintas dentro de la tolerancia."""
    distintos: list[float] = []
    for xi, _ in puntos:
        if not any(abs(xi - x_prev) <= tol for x_prev in distintos):
            distintos.append(xi)
    return len(distintos)


def validar_datos(
    puntos: list[tuple[float, float]],
    grado: int,
    tol: float = _TOLERANCIA,
) -> None:
    """Valida puntos y grado del polinomio de regresión."""
    n = len(puntos)
    if n < 2:
        raise ValueError("La regresión polinomial requiere al menos 2 puntos.")
    if grado < 1:
        raise ValueError("El grado del polinomio debe ser al menos 1.")
    if grado >= n:
        raise ValueError(
            f"Para ajustar un polinomio de grado {grado} se necesitan al menos "
            f"{grado + 1} puntos (se ingresaron {n})."
        )

    for i, (xi, yi) in enumerate(puntos):
        if not (math.isfinite(xi) and math.isfinite(yi)):
            raise ValueError(f"El punto {i + 1} contiene valores no finitos.")

    n_distintos = _contar_x_distintos(puntos, tol=tol)
    if n_distintos < grado + 1:
        raise ValueError(
            f"Se necesitan al menos {grado + 1} valores distintos de x para un "
            f"polinomio de grado {grado} (solo hay {n_distintos})."
        )


def _formatear_potencia_x(grado: int) -> str:
    """Devuelve '', 'x' o 'x^k' según el grado."""
    if grado == 0:
        return ""
    if grado == 1:
        return "x"
    return f"x^{grado}"


def formatear_polinomio(
    coeficientes: list[float],
    coeficientes_exactos: list[Fraction] | None = None,
    orden_descendente: bool = True,
    decimales: int = 6,
) -> str:
    """Devuelve la representación legible de y_hat(x)."""
    n = len(coeficientes)
    indices = list(range(n - 1, -1, -1)) if orden_descendente else list(range(n))
    partes: list[str] = []

    for k in indices:
        if coeficientes_exactos is not None:
            frac = coeficientes_exactos[k]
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
            val = normalizar_cero(coeficientes[k])
            if abs(val) <= 1e-13:
                continue
            negativo = val < 0
            mag_txt = formatear_numero(abs(val), decimales=decimales)
            es_uno = abs(abs(val) - 1.0) <= 1e-12

        potencia = _formatear_potencia_x(k)
        if k == 0:
            termino = mag_txt
        elif es_uno:
            termino = potencia
        elif coeficientes_exactos is not None and abs(coeficientes_exactos[k]).denominator != 1:
            termino = f"{mag_txt}*{potencia}"
        else:
            termino = f"{mag_txt}{potencia}"

        if not partes:
            partes.append(f"-{termino}" if negativo else termino)
        elif negativo:
            partes.append(f"- {termino}")
        else:
            partes.append(f"+ {termino}")

    return " ".join(partes) if partes else "0"


def resolver_exacto(matriz_frac: list[list[Fraction]]) -> list[Fraction] | None:
    """Resuelve el sistema normal [A | b] con aritmética racional exacta (Fraction)."""
    n = len(matriz_frac)
    a = [fila[:] for fila in matriz_frac]

    for k in range(n):
        pivote = next((i for i in range(k, n) if a[i][k] != 0), None)
        if pivote is None:
            return None
        if pivote != k:
            a[k], a[pivote] = a[pivote], a[k]

        for i in range(k + 1, n):
            if a[i][k] == 0:
                continue
            factor = a[i][k] / a[k][k]
            for j in range(k, n + 1):
                a[i][j] -= factor * a[k][j]

    solucion = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        if a[i][i] == 0:
            return None
        suma = sum(a[i][j] * solucion[j] for j in range(i + 1, n))
        solucion[i] = (a[i][n] - suma) / a[i][i]
    return solucion


def resolver_sistema_paso_a_paso(
    matriz: list[list[float]],
    tol: float = _TOLERANCIA,
) -> dict:
    """Resuelve [A | b] por Eliminación Gaussiana con pivoteo parcial y registra los pasos."""
    n = len(matriz)
    a = [[float(val) for val in fila] for fila in matriz]

    pasos_eliminacion: list[dict] = []
    pasos_sustitucion: list[dict] = []
    intercambios = 0

    for k in range(n - 1):
        etapa_ops: list[dict] = []
        fila_pivote = max(range(k, n), key=lambda r: abs(a[r][k]))

        if abs(a[fila_pivote][k]) <= tol:
            return {
                "estado": "singular",
                "solucion": None,
                "pasos_eliminacion": pasos_eliminacion,
                "pasos_sustitucion": pasos_sustitucion,
                "intercambios": intercambios,
                "matriz_escalonada": a,
            }

        if fila_pivote != k and abs(a[fila_pivote][k]) > abs(a[k][k]) + tol:
            a[k], a[fila_pivote] = a[fila_pivote], a[k]
            intercambios += 1
            etapa_ops.append(
                {
                    "tipo": "intercambio",
                    "descripcion": f"Pivoteo parcial: F{k + 1} <-> F{fila_pivote + 1}",
                    "matriz": [fila[:] for fila in a],
                }
            )

        for i in range(k + 1, n):
            if abs(a[i][k]) <= tol:
                etapa_ops.append(
                    {
                        "tipo": "omitida",
                        "descripcion": f"F{i + 1}: el elemento en columna {k + 1} ya es 0.",
                        "matriz": None,
                    }
                )
                continue

            factor = a[i][k] / a[k][k]
            a[i][k] = 0.0
            for j in range(k + 1, n + 1):
                a[i][j] = normalizar_cero(a[i][j] - factor * a[k][j], tol=1e-14)

            etapa_ops.append(
                {
                    "tipo": "eliminacion",
                    "descripcion": (
                        f"F{i + 1} <- F{i + 1} - ({formatear_numero(factor)}) * F{k + 1}"
                    ),
                    "matriz": [fila[:] for fila in a],
                }
            )

        pasos_eliminacion.append({"etapa": k + 1, "operaciones": etapa_ops})

    if abs(a[n - 1][n - 1]) <= tol:
        return {
            "estado": "singular",
            "solucion": None,
            "pasos_eliminacion": pasos_eliminacion,
            "pasos_sustitucion": pasos_sustitucion,
            "intercambios": intercambios,
            "matriz_escalonada": a,
        }

    solucion = [0.0] * n
    for i in range(n - 1, -1, -1):
        if abs(a[i][i]) <= tol:
            return {
                "estado": "singular",
                "solucion": None,
                "pasos_eliminacion": pasos_eliminacion,
                "pasos_sustitucion": pasos_sustitucion,
                "intercambios": intercambios,
                "matriz_escalonada": a,
            }

        suma = sum(a[i][j] * solucion[j] for j in range(i + 1, n))
        solucion[i] = normalizar_cero((a[i][n] - suma) / a[i][i], tol=1e-14)

        terminos_suma = [
            f"({formatear_numero(a[i][j])})*({formatear_numero(solucion[j])})"
            for j in range(i + 1, n)
            if abs(a[i][j]) > tol
        ]
        rhs_txt = formatear_numero(a[i][n])
        if terminos_suma:
            numerador = f"{rhs_txt} - [{' + '.join(terminos_suma)}]"
        else:
            numerador = rhs_txt

        pasos_sustitucion.append(
            {
                "variable": f"a_{i}",
                "expresion": f"({numerador}) / ({formatear_numero(a[i][i])})",
                "valor": solucion[i],
            }
        )

    return {
        "estado": "unica",
        "solucion": solucion,
        "pasos_eliminacion": pasos_eliminacion,
        "pasos_sustitucion": pasos_sustitucion,
        "intercambios": intercambios,
        "matriz_escalonada": a,
    }


def _formatear_ecuacion_normal_numerica(
    coefs: list[float], rhs: float
) -> str:
    """Formatea una ecuación lineal numérica en a_0, a_1, ..., a_m."""
    partes: list[str] = []
    for j, val in enumerate(coefs):
        v = normalizar_cero(val)
        v_txt = formatear_numero(abs(v))
        var = f"a_{j}"
        if not partes:
            signo = "-" if v < 0 else ""
            partes.append(f"{signo}{v_txt}*{var}")
        elif v < 0:
            partes.append(f"- {v_txt}*{var}")
        else:
            partes.append(f"+ {v_txt}*{var}")
    return f"{' '.join(partes)} = {formatear_numero(rhs)}"


def _formatear_ecuacion_normal_simbolica(k: int, m: int, n: int) -> str:
    """Formatea simbólicamente la k-ésima ecuación normal con sumatorias."""
    lhs_terminos: list[str] = []
    for j in range(m + 1):
        p = k + j
        if p == 0:
            coef_sim = f"{n}"
        elif p == 1:
            coef_sim = "(Σx_i)"
        else:
            coef_sim = f"(Σx_i^{p})"
        lhs_terminos.append(f"{coef_sim}*a_{j}")

    if k == 0:
        rhs_sim = "Σy_i"
    elif k == 1:
        rhs_sim = "Σ(x_i*y_i)"
    else:
        rhs_sim = f"Σ(x_i^{k}*y_i)"
    return f"{' + '.join(lhs_terminos)} = {rhs_sim}"


def evaluar_polinomio(
    coeficientes: list[float],
    x_eval: float,
    coeficientes_exactos: list[Fraction] | None = None,
    x_exacto: Fraction | None = None,
) -> dict:
    """Evalúa y_hat(x_eval) con Horner y registra cada término a_k * x^k."""
    grado = len(coeficientes) - 1
    acum = 0.0
    for k in range(grado, -1, -1):
        acum = normalizar_cero(acum * x_eval + coeficientes[k], tol=1e-15)

    terminos: list[dict] = []
    for k, c_k in enumerate(coeficientes):
        pot = x_eval ** k
        contrib = normalizar_cero(c_k * pot, tol=1e-15)
        terminos.append(
            {
                "grado": k,
                "coeficiente": c_k,
                "potencia": pot,
                "contribucion": contrib,
            }
        )

    resultado_exacto: Fraction | None = None
    if coeficientes_exactos is not None and x_exacto is not None:
        acc_f = Fraction(0)
        for k in range(grado, -1, -1):
            acc_f = acc_f * x_exacto + coeficientes_exactos[k]
        resultado_exacto = acc_f

    return {
        "x": x_eval,
        "x_exacto": x_exacto,
        "resultado": acum,
        "resultado_exacto": resultado_exacto,
        "terminos": terminos,
    }


def ajustar_regresion_polinomial(
    puntos: list[tuple[float, float]],
    grado: int,
    puntos_exactos: list[tuple[Fraction, Fraction]] | None = None,
) -> dict:
    """Ejecuta la regresión polinomial de grado m por mínimos cuadrados."""
    validar_datos(puntos, grado)
    n = len(puntos)
    m = grado

    columnas_aux: list[dict] = [
        {
            "titulo": "x_i",
            "valores": [xi for xi, _ in puntos],
            "suma": normalizar_cero(sum(xi for xi, _ in puntos)),
        },
        {
            "titulo": "y_i",
            "valores": [yi for _, yi in puntos],
            "suma": normalizar_cero(sum(yi for _, yi in puntos)),
        },
    ]

    sumas_potencias_x: list[float] = [float(n)]
    for p in range(1, 2 * m + 1):
        vals_p = [normalizar_cero(xi ** p) for xi, _ in puntos]
        suma_p = normalizar_cero(sum(vals_p))
        sumas_potencias_x.append(suma_p)
        if p >= 2:
            columnas_aux.append(
                {
                    "titulo": f"x_i^{p}",
                    "valores": vals_p,
                    "suma": suma_p,
                }
            )

    sumas_xk_y: list[float] = [columnas_aux[1]["suma"]]
    for k in range(1, m + 1):
        vals_ky = [normalizar_cero((xi ** k) * yi) for xi, yi in puntos]
        suma_ky = normalizar_cero(sum(vals_ky))
        sumas_xk_y.append(suma_ky)
        titulo_ky = "x_i*y_i" if k == 1 else f"x_i^{k}*y_i"
        columnas_aux.append(
            {
                "titulo": titulo_ky,
                "valores": vals_ky,
                "suma": suma_ky,
            }
        )

    matriz_normal: list[list[float]] = []
    ecuaciones_simbolicas: list[str] = []
    ecuaciones_numericas: list[str] = []

    for k in range(m + 1):
        fila = [sumas_potencias_x[k + j] for j in range(m + 1)]
        rhs = sumas_xk_y[k]
        ecuaciones_simbolicas.append(_formatear_ecuacion_normal_simbolica(k, m, n))
        ecuaciones_numericas.append(_formatear_ecuacion_normal_numerica(fila, rhs))
        matriz_normal.append(fila + [rhs])

    matriz_exacta: list[list[Fraction]] | None = None
    if puntos_exactos is not None and len(puntos_exactos) == n:
        sum_x_f = [Fraction(n)] + [
            sum(xf ** p for xf, _ in puntos_exactos) for p in range(1, 2 * m + 1)
        ]
        sum_xy_f = [
            sum((xf ** k) * yf for xf, yf in puntos_exactos) for k in range(m + 1)
        ]
        matriz_exacta = [
            [sum_x_f[k + j] for j in range(m + 1)] + [sum_xy_f[k]]
            for k in range(m + 1)
        ]

    resolucion = resolver_sistema_paso_a_paso(matriz_normal)
    if resolucion["estado"] != "unica":
        raise RuntimeError(
            "El sistema normal resultó singular o mal condicionado; "
            "verifique la cantidad de puntos distintos o reduzca el grado."
        )

    coefs = resolucion["solucion"]
    coefs_exactos: list[Fraction] | None = (
        resolver_exacto(matriz_exacta) if matriz_exacta is not None else None
    )

    ys = [yi for _, yi in puntos]
    y_prom = sum(ys) / n
    st = 0.0
    sr = 0.0
    filas_ajuste: list[dict] = []

    for idx, (xi, yi) in enumerate(puntos, start=1):
        ev = evaluar_polinomio(coefs, xi)
        y_est = ev["resultado"]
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
            }
        )

    sr = normalizar_cero(sr)
    st = normalizar_cero(st)
    ecm = sr / n
    rmse = math.sqrt(ecm)
    grados_libertad = n - (m + 1)
    error_estandar = math.sqrt(sr / grados_libertad) if grados_libertad > 0 else None

    if st > _TOLERANCIA:
        r2: float | None = max(0.0, 1.0 - (sr / st))
        r_corr: float | None = math.sqrt(r2)
    elif sr <= _TOLERANCIA:
        r2 = 1.0
        r_corr = None
    else:
        r2 = None
        r_corr = None

    return {
        "n": n,
        "grado": m,
        "puntos": puntos,
        "puntos_exactos": puntos_exactos,
        "columnas_auxiliares": columnas_aux,
        "ecuaciones_simbolicas": ecuaciones_simbolicas,
        "ecuaciones_numericas": ecuaciones_numericas,
        "matriz_normal": matriz_normal,
        "resolucion": resolucion,
        "coeficientes": coefs,
        "coeficientes_exactos": coefs_exactos,
        "polinomio_desc_str": formatear_polinomio(coefs, orden_descendente=True),
        "polinomio_asc_str": formatear_polinomio(coefs, orden_descendente=False),
        "polinomio_exacto_str": (
            formatear_polinomio(
                coefs, coeficientes_exactos=coefs_exactos, orden_descendente=True
            )
            if coefs_exactos is not None
            else None
        ),
        "filas_ajuste": filas_ajuste,
        "metricas": {
            "st": st,
            "sr": sr,
            "ecm": ecm,
            "rmse": rmse,
            "error_estandar": error_estandar,
            "grados_libertad": grados_libertad,
            "r2": r2,
            "r": r_corr,
        },
    }


def _modelo_general_str(grado: int) -> str:
    """Genera 'y_hat(x) = a_0 + a_1*x + a_2*x^2 + ...'."""
    terminos = ["a_0", "a_1*x"]
    for k in range(2, grado + 1):
        terminos.append(f"a_{k}*x^{k}")
    return f"y_hat(x) = {' + '.join(terminos)}"


def imprimir_resultados(resultado: dict, decimales: int = 4) -> None:
    """Imprime el paso a paso completo de la regresión polinomial y sus métricas."""
    n = resultado["n"]
    m = resultado["grado"]
    cols = resultado["columnas_auxiliares"]
    res = resultado["resolucion"]
    coefs = resultado["coeficientes"]
    coefs_ex = resultado["coeficientes_exactos"]
    met = resultado["metricas"]

    print("\n" + "=" * 72)
    print("MÉTODO NUMÉRICO: REGRESIÓN POLINOMIAL (MÍNIMOS CUADRADOS)")
    print("=" * 72)
    print(f"Cantidad de puntos : n = {n}")
    print(f"Grado del polinomio: m = {m}")
    print(f"Modelo polinomial  : {_modelo_general_str(m)}")

    print("\n=== PASO 1: PLANTEO DE MÍNIMOS CUADRADOS ===")
    print(
        f"S_r(a_0, ..., a_{m}) = Σ_{{i=1}}^{{{n}}} [ y_i - (a_0 + a_1*x_i + ... + a_{m}*x_i^{m}) ]^2"
    )
    print("Igualando las derivadas parciales ∂S_r/∂a_k = 0 (k = 0, ..., m):")
    for idx, eq_sim in enumerate(resultado["ecuaciones_simbolicas"], start=1):
        print(f"  ({idx}) {eq_sim}")

    print("\n=== PASO 2: TABLA DE CÁLCULOS AUXILIARES ===")
    encabezados = ["i"] + [c["titulo"] for c in cols]
    filas_txt = []
    for idx in range(n):
        fila = [str(idx + 1)] + [
            f"{normalizar_cero(c['valores'][idx]):.{decimales}f}" for c in cols
        ]
        filas_txt.append(fila)
    fila_suma = ["Σ"] + [f"{c['suma']:.{decimales}f}" for c in cols]
    anchos = [
        max(len(encabezados[j]), *(len(r[j]) for r in filas_txt), len(fila_suma[j]))
        for j in range(len(encabezados))
    ]
    fmt = lambda celdas: " | ".join(c.rjust(anchos[j]) for j, c in enumerate(celdas))
    sep = "-+-".join("-" * w for w in anchos)
    print(fmt(encabezados))
    print(sep)
    for r in filas_txt:
        print(fmt(r))
    print(sep)
    print(fmt(fila_suma))

    print("\n=== PASO 3: SISTEMA DE ECUACIONES NORMALES ===")
    for idx, eq_num in enumerate(resultado["ecuaciones_numericas"], start=1):
        print(f"  ({idx}) {eq_num}")

    incognitas = ", ".join(f"a_{k}" for k in range(m + 1))
    print(f"\nMatriz ampliada [A | b] (orden de incógnitas: [{incognitas}]):")
    print(formatear_matriz(resultado["matriz_normal"], decimales=decimales))

    print("\n=== PASO 4: RESOLUCIÓN DEL SISTEMA (ELIMINACIÓN GAUSSIANA) ===")
    for etapa in res["pasos_eliminacion"]:
        print(f"\n--- Etapa {etapa['etapa']} (columna pivote {etapa['etapa']}) ---")
        for op in etapa["operaciones"]:
            print(f"  {op['descripcion']}")
            if op["matriz"] is not None:
                print(formatear_matriz(op["matriz"], decimales=decimales))

    print(f"\nIntercambios de filas (pivoteo parcial): {res['intercambios']}")
    print("\nMatriz escalonada resultante:")
    print(formatear_matriz(res["matriz_escalonada"], decimales=decimales))

    print("\n--- Sustitución hacia atrás ---")
    for paso in res["pasos_sustitucion"]:
        print(f"  {paso['variable']} = {paso['expresion']} = {paso['valor']:.8g}")

    print("\n" + "=" * 72)
    print("RESULTADO: POLINOMIO DE REGRESIÓN")
    print("=" * 72)
    print("\nCoeficientes encontrados:")
    for k, val in enumerate(coefs):
        extra = (
            f"  (exacto: {formatear_fraccion(coefs_ex[k])})"
            if coefs_ex is not None
            else ""
        )
        print(f"  a_{k} = {val:.10g}{extra}")

    print(f"\nPolinomio (orden descendente): y_hat(x) = {resultado['polinomio_desc_str']}")
    print(f"Polinomio (orden ascendente) : y_hat(x) = {resultado['polinomio_asc_str']}")
    if (
        resultado["polinomio_exacto_str"] is not None
        and resultado["polinomio_exacto_str"] != resultado["polinomio_desc_str"]
    ):
        print(f"Polinomio (forma exacta)     : y_hat(x) = {resultado['polinomio_exacto_str']}")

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
        print(
            f"  Error estándar del estimado (S_y/x): No definido "
            f"(n = m + 1 = {n}, sin grados de libertad)"
        )
    print(f"  Error cuadrático medio (ECM)       : {met['ecm']:.6e}")
    print(f"  Raíz del ECM (RMSE)                : {met['rmse']:.6e}")
    if met["r2"] is not None:
        print(f"  Coeficiente de determinación (R^2) : {met['r2']:.6f}")
    else:
        print("  Coeficiente de determinación (R^2) : Indefinido (S_t = 0)")
    if met["r"] is not None:
        print(f"  Coeficiente de correlación (r)     : {met['r']:.6f}")


def imprimir_evaluacion(ev: dict, valor_real: float | None = None) -> None:
    """Imprime paso a paso la evaluación del polinomio ajustado y_hat(x)."""
    x_txt = formatear_numero(ev["x"])
    x_env = f"({x_txt})" if ev["x"] < 0 else x_txt

    print(f"\n--- Evaluación de y_hat({x_txt}) ---")
    partes_sust: list[str] = []
    for t in ev["terminos"]:
        k = t["grado"]
        c_txt = formatear_numero(t["coeficiente"])
        if k == 0:
            partes_sust.append(c_txt)
        elif k == 1:
            partes_sust.append(f"({c_txt})*{x_env}")
        else:
            partes_sust.append(f"({c_txt})*{x_env}^{k}")
    print(f"Sustitución : y_hat({x_txt}) = {' + '.join(partes_sust)}")

    print("Desarrollo por términos:")
    for t in ev["terminos"]:
        k = t["grado"]
        c_txt = formatear_numero(t["coeficiente"])
        pot_txt = formatear_numero(t["potencia"])
        contrib_txt = f"{t['contribucion']:.10g}"
        if k == 0:
            print(f"  Grado {k}: {c_txt} = {contrib_txt}")
        else:
            print(f"  Grado {k}: ({c_txt}) * ({pot_txt}) = {contrib_txt}")

    res_txt = f"{ev['resultado']:.10g}"
    if ev["resultado_exacto"] is not None:
        ex_txt = formatear_fraccion(ev["resultado_exacto"])
        print(f"\nResultado: y_hat({x_txt}) = {res_txt}  (exacto: {ex_txt})")
    else:
        print(f"\nResultado: y_hat({x_txt}) = {res_txt}")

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


def leer_datos() -> tuple[list[tuple[float, float]], int, list[tuple[Fraction, Fraction]] | None]:
    """Solicita al usuario los puntos (x_i, y_i) y el grado m del polinomio."""
    while True:
        try:
            n = int(input("Ingrese la cantidad de puntos (n >= 2): ").strip())
            if n < 2:
                print("Error: la regresión polinomial requiere al menos 2 puntos.")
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

    n_distintos = _contar_x_distintos(puntos)
    max_grado = min(n - 1, n_distintos - 1)
    if max_grado < 1:
        raise ValueError(
            "Todos los puntos ingresados tienen el mismo x; "
            "se necesitan al menos 2 abscisas distintas."
        )

    while True:
        try:
            m = int(
                input(
                    f"\nIngrese el grado del polinomio (1 <= m <= {max_grado}): "
                ).strip()
            )
            validar_datos(puntos, m)
            break
        except ValueError as err:
            print(f"Error: {err}")

    return puntos, m, (puntos_exactos if todos_exactos else None)


def menu_evaluacion(resultado: dict) -> None:
    """Menú interactivo para evaluar el polinomio ajustado en distintos valores."""
    coefs = resultado["coeficientes"]
    coefs_ex = resultado["coeficientes_exactos"]

    print("\n" + "=" * 72)
    print("EVALUACIÓN DEL POLINOMIO AJUSTADO")
    print("=" * 72)
    print(f"Polinomio obtenido: y_hat(x) = {resultado['polinomio_desc_str']}")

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

        ev = evaluar_polinomio(
            coefs,
            x_val,
            coeficientes_exactos=coefs_ex,
            x_exacto=x_frac,
        )
        imprimir_evaluacion(ev, valor_real=valor_real)


def main() -> None:
    """Punto de entrada interactivo del programa."""
    print("=== MÉTODO NUMÉRICO: REGRESIÓN POLINOMIAL (MÍNIMOS CUADRADOS) ===")
    try:
        puntos, grado, puntos_exactos = leer_datos()
        resultado = ajustar_regresion_polinomial(
            puntos, grado, puntos_exactos=puntos_exactos
        )
    except Exception as err:
        print(f"\nError al calcular la regresión polinomial: {err}")
        return

    imprimir_resultados(resultado)
    menu_evaluacion(resultado)


if __name__ == "__main__":
    main()
