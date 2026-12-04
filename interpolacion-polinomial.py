"""Método numérico de Interpolación Polinomial (método directo / Vandermonde).

A partir de una tabla de n puntos (x_i, y_i) con abscisas x_i distintas:
- Plantea el polinomio interpolante de grado <= n - 1:
      P(x) = a_0 + a_1*x + a_2*x^2 + ... + a_{n-1}*x^{n-1}
- Construye paso a paso las ecuaciones P(x_i) = y_i y la matriz de Vandermonde
  ampliada [V | y]
- Resuelve el sistema lineal paso a paso mediante Eliminación Gaussiana con
  pivoteo parcial y sustitución hacia atrás (y aritmética racional exacta
  cuando los datos de entrada son racionales)
- Muestra los coeficientes, el polinomio resultante P(x) y una tabla de
  verificación en los nodos ingresados
- Ofrece una opción interactiva para evaluar P(x) en cualquier valor de x,
  mostrando el desarrollo paso a paso de la evaluación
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
    """Devuelve una representación alineada de la matriz ampliada [V | y]."""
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
    """Verifica que haya al menos un punto y que todas las abscisas x_i sean distintas."""
    if not puntos:
        raise ValueError("Debe ingresar al menos un punto.")

    n = len(puntos)
    for i in range(n):
        xi, yi = puntos[i]
        if not (math.isfinite(xi) and math.isfinite(yi)):
            raise ValueError(f"El punto {i + 1} contiene valores no finitos.")
        for j in range(i + 1, n):
            xj, yj = puntos[j]
            if abs(xi - xj) <= tol:
                if abs(yi - yj) > tol:
                    raise ValueError(
                        f"Los puntos {i + 1} y {j + 1} tienen el mismo x = {formatear_numero(xi)} "
                        f"con distinto y ({formatear_numero(yi)} y {formatear_numero(yj)}); "
                        "ninguna función polinomial puede pasar por ambos."
                    )
                raise ValueError(
                    f"Los puntos {i + 1} y {j + 1} tienen x duplicado ({formatear_numero(xi)}). "
                    "Los nodos x_i deben ser todos distintos."
                )


def _formatear_ecuacion_evaluada(x_val: float, y_val: float, grado: int) -> str:
    """Formatea la ecuación numérica resultante al evaluar P(x_i) = y_i."""
    partes: list[str] = []
    for k in range(grado + 1):
        coef = normalizar_cero(x_val ** k)
        coef_txt = formatear_numero(abs(coef))
        var = f"a_{k}"
        if not partes:
            signo = "-" if coef < 0 else ""
            partes.append(f"{signo}{coef_txt}*{var}")
        elif coef < 0:
            partes.append(f"- {coef_txt}*{var}")
        else:
            partes.append(f"+ {coef_txt}*{var}")
    return f"{' '.join(partes)} = {formatear_numero(y_val)}"


def _formatear_ecuacion_simbolica(x_val: float, y_val: float, grado: int) -> str:
    """Formatea P(x_i) = a_0 + a_1*(x_i) + a_2*(x_i)^2 + ... = y_i."""
    x_txt = formatear_numero(x_val)
    x_env = f"({x_txt})" if x_val < 0 else x_txt
    terminos = ["a_0"]
    if grado >= 1:
        terminos.append(f"a_1*{x_env}")
    for k in range(2, grado + 1):
        terminos.append(f"a_{k}*{x_env}^{k}")
    return f"P({x_txt}) = {' + '.join(terminos)} = {formatear_numero(y_val)}"


def construir_sistema_vandermonde(
    puntos: list[tuple[float, float]],
    puntos_exactos: list[tuple[Fraction, Fraction]] | None = None,
) -> dict:
    """Construye la matriz ampliada de Vandermonde [V | y] y sus ecuaciones."""
    validar_puntos(puntos)
    n = len(puntos)
    grado = n - 1

    matriz: list[list[float]] = []
    ecuaciones_simbolicas: list[str] = []
    ecuaciones_numericas: list[str] = []

    for x_i, y_i in puntos:
        fila = [normalizar_cero(x_i ** k) for k in range(n)]
        fila.append(normalizar_cero(y_i))
        matriz.append(fila)
        ecuaciones_simbolicas.append(_formatear_ecuacion_simbolica(x_i, y_i, grado))
        ecuaciones_numericas.append(_formatear_ecuacion_evaluada(x_i, y_i, grado))

    matriz_exacta: list[list[Fraction]] | None = None
    if puntos_exactos is not None and len(puntos_exactos) == n:
        matriz_exacta = []
        for x_f, y_f in puntos_exactos:
            fila_f = [x_f ** k for k in range(n)]
            fila_f.append(y_f)
            matriz_exacta.append(fila_f)

    return {
        "n": n,
        "grado": grado,
        "matriz": matriz,
        "matriz_exacta": matriz_exacta,
        "ecuaciones_simbolicas": ecuaciones_simbolicas,
        "ecuaciones_numericas": ecuaciones_numericas,
    }


def resolver_exacto(matriz_frac: list[list[Fraction]]) -> list[Fraction] | None:
    """Resuelve el sistema [V | y] con aritmética racional exacta (Fraction)."""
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
    """Resuelve [V | y] por Eliminación Gaussiana con pivoteo parcial y registra los pasos."""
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
                    "descripcion": (
                        f"Pivoteo parcial: F{k + 1} <-> F{fila_pivote + 1}"
                    ),
                    "matriz": [fila[:] for fila in a],
                }
            )

        for i in range(k + 1, n):
            if abs(a[i][k]) <= tol:
                etapa_ops.append(
                    {
                        "tipo": "omitida",
                        "descripcion": (
                            f"F{i + 1}: el elemento en columna {k + 1} ya es 0."
                        ),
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
    """Devuelve la representación legible de P(x)."""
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


def evaluar_polinomio(
    coeficientes: list[float],
    x_eval: float,
    coeficientes_exactos: list[Fraction] | None = None,
    x_exacto: Fraction | None = None,
) -> dict:
    """Evalúa P(x_eval) con método de Horner y registra cada término a_k * x^k."""
    grado = len(coeficientes) - 1

    # Método de Horner (mayor grado a menor grado) para estabilidad numérica.
    acum = 0.0
    pasos_horner: list[dict] = []
    for k in range(grado, -1, -1):
        prev = acum
        acum = normalizar_cero(acum * x_eval + coeficientes[k], tol=1e-15)
        pasos_horner.append(
            {
                "k": k,
                "prev": prev,
                "coef": coeficientes[k],
                "acum": acum,
            }
        )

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
        "pasos_horner": pasos_horner,
    }


def interpolar_polinomio(
    puntos: list[tuple[float, float]],
    puntos_exactos: list[tuple[Fraction, Fraction]] | None = None,
) -> dict:
    """Ejecuta el proceso completo de interpolación polinomial."""
    sistema = construir_sistema_vandermonde(puntos, puntos_exactos=puntos_exactos)
    resolucion = resolver_sistema_paso_a_paso(sistema["matriz"])

    if resolucion["estado"] != "unica":
        raise RuntimeError(
            "El sistema de Vandermonde resultó singular o mal condicionado; "
            "verifique que los puntos x_i no estén repetidos ni casi coincidentes."
        )

    coefs = resolucion["solucion"]
    coefs_exactos: list[Fraction] | None = None
    if sistema["matriz_exacta"] is not None:
        coefs_exactos = resolver_exacto(sistema["matriz_exacta"])

    verificacion: list[dict] = []
    max_error_nodos = 0.0
    for idx, (xi, yi) in enumerate(puntos):
        ev = evaluar_polinomio(coefs, xi)
        p_xi = ev["resultado"]
        err = abs(yi - p_xi)
        max_error_nodos = max(max_error_nodos, err)
        verificacion.append(
            {
                "i": idx,
                "x": xi,
                "y": yi,
                "p_x": p_xi,
                "error": err,
            }
        )

    return {
        "puntos": puntos,
        "puntos_exactos": puntos_exactos,
        "n": sistema["n"],
        "grado": sistema["grado"],
        "sistema": sistema,
        "resolucion": resolucion,
        "coeficientes": coefs,
        "coeficientes_exactos": coefs_exactos,
        "polinomio_str": formatear_polinomio(coefs, orden_descendente=True),
        "polinomio_asc_str": formatear_polinomio(coefs, orden_descendente=False),
        "polinomio_exacto_str": (
            formatear_polinomio(coefs, coeficientes_exactos=coefs_exactos, orden_descendente=True)
            if coefs_exactos is not None
            else None
        ),
        "verificacion": verificacion,
        "max_error_nodos": max_error_nodos,
    }


def _modelo_general_str(grado: int) -> str:
    """Genera 'P(x) = a_0 + a_1*x + a_2*x^2 + ...' para el grado dado."""
    terminos = ["a_0"]
    if grado >= 1:
        terminos.append("a_1*x")
    for k in range(2, grado + 1):
        terminos.append(f"a_{k}*x^{k}")
    return f"P(x) = {' + '.join(terminos)}"


def imprimir_construccion_y_resultado(resultado: dict, decimales: int = 4) -> None:
    """Imprime el paso a paso completo de la construcción y el polinomio resultante."""
    n = resultado["n"]
    grado = resultado["grado"]
    sistema = resultado["sistema"]
    res = resultado["resolucion"]
    coefs = resultado["coeficientes"]
    coefs_ex = resultado["coeficientes_exactos"]

    print("\n" + "=" * 72)
    print("MÉTODO NUMÉRICO: INTERPOLACIÓN POLINOMIAL (VANDERMONDE)")
    print("=" * 72)
    print(f"Cantidad de puntos : n = {n}")
    print(f"Grado máximo       : n - 1 = {grado}")
    print(f"Forma general      : {_modelo_general_str(grado)}")

    print("\n--- Puntos ingresados ---")
    for i, (xi, yi) in enumerate(resultado["puntos"]):
        print(f"  (x_{i}, y_{i}) = ({formatear_numero(xi)}, {formatear_numero(yi)})")

    print("\n=== PASO 1: PLANTEO DE LAS ECUACIONES P(x_i) = y_i ===")
    for i in range(n):
        print(f"\nPunto {i + 1}:")
        print(f"  Sustitución : {sistema['ecuaciones_simbolicas'][i]}")
        print(f"  Ecuación    : {sistema['ecuaciones_numericas'][i]}")

    print("\n=== PASO 2: MATRIZ DE VANDERMONDE AMPLIADA [V | y] ===")
    enc_cols = ", ".join(f"a_{k}" for k in range(n))
    print(f"Orden de incógnitas: [{enc_cols}]")
    print(formatear_matriz(sistema["matriz"], decimales=decimales))

    if n > 1:
        print("\n=== PASO 3: RESOLUCIÓN DEL SISTEMA (ELIMINACIÓN GAUSSIANA) ===")
        for etapa in res["pasos_eliminacion"]:
            print(f"\n--- Etapa {etapa['etapa']} (columna pivote {etapa['etapa']}) ---")
            for op in etapa["operaciones"]:
                print(f"  {op['descripcion']}")
                if op["matriz"] is not None:
                    print(formatear_matriz(op["matriz"], decimales=decimales))

        print(f"\nIntercambios de filas (pivoteo parcial): {res['intercambios']}")
        print("\nMatriz escalonada resultante:")
        print(formatear_matriz(res["matriz_escalonada"], decimales=decimales))

        print("\n=== PASO 4: SUSTITUCIÓN HACIA ATRÁS ===")
        for paso in res["pasos_sustitucion"]:
            print(
                f"  {paso['variable']} = {paso['expresion']} = {paso['valor']:.8g}"
            )
    else:
        print("\n=== PASO 3: RESOLUCIÓN DIRECTA (1 PUNTO) ===")
        print(f"  a_0 = {coefs[0]:.8g}")

    print("\n" + "=" * 72)
    print("RESULTADO: POLINOMIO INTERPOLANTE")
    print("=" * 72)
    print("\nCoeficientes encontrados:")
    for k, val in enumerate(coefs):
        extra = (
            f"  (exacto: {formatear_fraccion(coefs_ex[k])})"
            if coefs_ex is not None
            else ""
        )
        print(f"  a_{k} = {val:.10g}{extra}")

    print(f"\nPolinomio (orden descendente): P(x) = {resultado['polinomio_str']}")
    print(f"Polinomio (orden ascendente) : P(x) = {resultado['polinomio_asc_str']}")
    if (
        resultado["polinomio_exacto_str"] is not None
        and resultado["polinomio_exacto_str"] != resultado["polinomio_str"]
    ):
        print(f"Polinomio (forma exacta)     : P(x) = {resultado['polinomio_exacto_str']}")

    print("\n--- Verificación en los puntos dados ---")
    cab = ["i", "x_i", "y_i", "P(x_i)", "|y_i - P(x_i)|"]
    filas_txt = [
        [
            str(item["i"]),
            formatear_numero(item["x"]),
            formatear_numero(item["y"]),
            f"{normalizar_cero(item['p_x']):.6f}",
            f"{item['error']:.3e}",
        ]
        for item in resultado["verificacion"]
    ]
    anchos = [
        max(len(cab[j]), *(len(fila[j]) for fila in filas_txt))
        for j in range(len(cab))
    ]
    print(" | ".join(cab[j].rjust(anchos[j]) for j in range(len(cab))))
    print("-+-".join("-" * w for w in anchos))
    for fila in filas_txt:
        print(" | ".join(fila[j].rjust(anchos[j]) for j in range(len(cab))))
    print(f"\nError máximo en los nodos: {resultado['max_error_nodos']:.3e}")


def imprimir_evaluacion(ev: dict, valor_real: float | None = None) -> None:
    """Imprime paso a paso la evaluación de P(x) en un punto dado."""
    x_txt = formatear_numero(ev["x"])
    x_env = f"({x_txt})" if ev["x"] < 0 else x_txt

    print(f"\n--- Evaluación de P({x_txt}) ---")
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
    print(f"Sustitución : P({x_txt}) = {' + '.join(partes_sust)}")

    print("Desarrollo por términos:")
    for t in ev["terminos"]:
        k = t["grado"]
        c_txt = formatear_numero(t["coeficiente"])
        pot_txt = formatear_numero(t["potencia"])
        contrib_txt = f"{t['contribucion']:.10g}"
        if k == 0:
            print(f"  Grado {k}: {c_txt} = {contrib_txt}")
        else:
            print(
                f"  Grado {k}: ({c_txt}) * ({pot_txt}) = {contrib_txt}"
            )

    res_txt = f"{ev['resultado']:.10g}"
    if ev["resultado_exacto"] is not None:
        ex_txt = formatear_fraccion(ev["resultado_exacto"])
        print(f"\nResultado: P({x_txt}) = {res_txt}  (exacto: {ex_txt})")
    else:
        print(f"\nResultado: P({x_txt}) = {res_txt}")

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
    """Solicita al usuario los puntos (x_i, y_i) a interpolar."""
    while True:
        try:
            n = int(input("Ingrese la cantidad de puntos (n >= 1): ").strip())
            if n < 1:
                print("Error: debe ingresar al menos 1 punto.")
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
            entrada = input(f"Punto {i + 1} (x_{i} y_{i}): ").strip()
            partes = _separar_par_punto(entrada)
            if len(partes) != 2:
                print(
                    f"Error: se esperaban 2 valores (x y) y se ingresaron {len(partes)}."
                )
                continue
            try:
                xf, x_val = parsear_numero(partes[0])
                yf, y_val = parsear_numero(partes[1])
                validar_puntos(puntos + [(x_val, y_val)])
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
    """Menú interactivo para evaluar el polinomio P(x) en distintos valores."""
    coefs = resultado["coeficientes"]
    coefs_ex = resultado["coeficientes_exactos"]

    print("\n" + "=" * 72)
    print("EVALUACIÓN DEL POLINOMIO")
    print("=" * 72)
    print(f"Polinomio obtenido: P(x) = {resultado['polinomio_str']}")

    while True:
        opcion = input(
            "\n¿Desea evaluar P(x) en un punto? [s/n]: "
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
    print("=== MÉTODO NUMÉRICO: INTERPOLACIÓN POLINOMIAL ===")
    puntos, puntos_exactos = leer_puntos()
    try:
        resultado = interpolar_polinomio(puntos, puntos_exactos=puntos_exactos)
    except Exception as err:
        print(f"\nError al construir el polinomio interpolante: {err}")
        return

    imprimir_construccion_y_resultado(resultado)
    menu_evaluacion(resultado)


if __name__ == "__main__":
    main()
