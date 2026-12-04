"""Método numérico de Mínimos Cuadrados para ajuste de curvas.

A partir de una tabla de datos (x, f(x)) y una función modelo ingresada por
el usuario (por ejemplo: f(x) = a + bx + ce^x), calcula y muestra:
- El planteo simbólico de la suma de errores cuadráticos S
- El resultado simbólico y numérico de las derivadas parciales ∂S/∂p_k = 0
- La tabla de cálculos auxiliares con sus columnas y sumatorias (Σ)
- El sistema de ecuaciones lineales resultante (ecuaciones y matriz [A | b])
- La solución del sistema (parámetros ajustados) y métricas de error del ajuste
"""

from __future__ import annotations

from fractions import Fraction
import math
import re
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    function_exponentiation,
    implicit_multiplication,
    parse_expr,
    split_symbols_custom,
    standard_transformations,
)
from sympy.printing.str import StrPrinter


_X_SYMBOL = sp.Symbol("x", real=True)

_FUNCIONES_Y_CONSTANTES: dict[str, object] = {
    "x": _X_SYMBOL,
    "e": sp.E,
    "E": sp.E,
    "pi": sp.pi,
    "exp": sp.exp,
    "ln": sp.log,
    "log": sp.log,
    "log10": lambda v: sp.log(v, 10),
    "sen": sp.sin,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "tg": sp.tan,
    "sqrt": sp.sqrt,
    "raiz": sp.sqrt,
    "abs": sp.Abs,
}

_NOMBRES_RESERVADOS = {
    "exp",
    "ln",
    "log",
    "log10",
    "sen",
    "sin",
    "cos",
    "tan",
    "tg",
    "sqrt",
    "raiz",
    "abs",
    "pi",
    "alpha",
    "beta",
    "gamma",
    "delta",
    "theta",
    "lambda",
    "sigma",
}

_GLOBAL_DICT_SEGURO = {
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
}


class _MathPrinter(StrPrinter):
    """Imprime expresiones simbólicas usando ^, e^x y ln(x)."""

    def _print_ExpBase(self, expr: sp.Expr) -> str:
        arg = expr.args[0]
        arg_str = self._print(arg)
        if arg.is_Symbol or (arg.is_Integer and arg >= 0):
            return f"e^{arg_str}"
        return f"e^({arg_str})"

    def _print_Pow(self, expr: sp.Expr, rational: bool = False) -> str:
        return super()._print_Pow(expr, rational=rational).replace("**", "^")

    def _print_log(self, expr: sp.Expr) -> str:
        if len(expr.args) == 1:
            return f"ln({self._print(expr.args[0])})"
        return super()._print_log(expr)


_PRINTER = _MathPrinter()


def formatear_expresion(expr: sp.Expr) -> str:
    """Convierte una expresión de SymPy a notación matemática legible."""
    return _PRINTER.doprint(expr)


def normalizar_cero(valor: float, tol: float = 1e-15) -> float:
    """Evita mostrar -0.0 o residuos numéricos menores a tol."""
    return 0.0 if abs(valor) < tol else valor


def _no_dividir_identificador(nombre: str) -> bool:
    """Evita dividir subíndices (a0, c_1) o nombres de funciones/constantes."""
    if re.fullmatch(r"[A-Za-z]+_?\d+", nombre):
        return False
    if nombre in _NOMBRES_RESERVADOS:
        return False
    return True


_TRANSFORMACIONES = standard_transformations + (
    split_symbols_custom(_no_dividir_identificador),
    implicit_multiplication,
    function_exponentiation,
    convert_xor,
)


def parsear_valor_numerico(texto: str) -> float:
    """Convierte un texto numérico (entero, decimal, fracción o expr) en float."""
    limpio = texto.strip().replace(",", ".")
    if not limpio:
        raise ValueError("Valor vacío.")
    try:
        return float(Fraction(limpio))
    except ValueError:
        pass

    expr = parse_expr(
        limpio,
        local_dict={k: v for k, v in _FUNCIONES_Y_CONSTANTES.items() if k != "x"},
        global_dict=_GLOBAL_DICT_SEGURO,
        transformations=_TRANSFORMACIONES,
    )
    if expr.free_symbols:
        raise ValueError(f"El valor '{texto}' contiene símbolos no numéricos.")
    val = complex(expr.evalf())
    if abs(val.imag) > 1e-12:
        raise ValueError(f"El valor '{texto}' no es un número real.")
    res = float(val.real)
    if not math.isfinite(res):
        raise ValueError(f"El valor '{texto}' no es finito.")
    return res


def _extraer_lado_derecho(texto: str) -> str:
    """Elimina prefijos como 'f(x) =' o 'y =' si están presentes."""
    limpio = texto.strip()
    if "=" in limpio:
        izq, der = limpio.split("=", 1)
        if not izq.strip():
            raise ValueError("Falta la expresión a la izquierda de '='.")
        limpio = der.strip()
    if not limpio:
        raise ValueError("La función modelo no puede estar vacía.")
    return limpio


def _ordenar_parametros_por_aparicion(
    parametros: set[sp.Symbol], texto_modelo: str
) -> list[sp.Symbol]:
    """Ordena los parámetros según su primera aparición en la expresión."""

    def clave_orden(sym: sp.Symbol) -> tuple[int, str]:
        nombre = sym.name
        if len(nombre) > 1:
            match = re.search(rf"(?<![A-Za-z0-9_]){re.escape(nombre)}(?![A-Za-z0-9_])", texto_modelo)
            pos = match.start() if match else texto_modelo.find(nombre)
        else:
            pos = texto_modelo.find(nombre)
        return (pos if pos >= 0 else len(texto_modelo) + 1, nombre)

    return sorted(parametros, key=clave_orden)


def parsear_funcion_modelo(
    texto: str,
) -> tuple[sp.Expr, sp.Symbol, list[sp.Symbol]]:
    """Parsea la función modelo f(x) y detecta los parámetros incógnita."""
    lado_derecho = _extraer_lado_derecho(texto)
    expr = parse_expr(
        lado_derecho,
        local_dict=_FUNCIONES_Y_CONSTANTES,
        global_dict=_GLOBAL_DICT_SEGURO,
        transformations=_TRANSFORMACIONES,
    )
    simbolos_libres = set(expr.free_symbols)
    parametros_set = simbolos_libres - {_X_SYMBOL}
    if not parametros_set:
        raise ValueError(
            "La función debe contener al menos un parámetro desconocido "
            "(por ejemplo: a, b, c)."
        )
    parametros = _ordenar_parametros_por_aparicion(parametros_set, lado_derecho)
    return expr, _X_SYMBOL, parametros


def es_lineal_en_parametros(
    expr: sp.Expr, parametros: list[sp.Symbol]
) -> bool:
    """Verifica si f(x) es lineal (afín) respecto a todos los parámetros."""
    conj_params = set(parametros)
    for p in parametros:
        derivada = sp.diff(expr, p)
        if derivada.free_symbols & conj_params:
            return False
    return True


def _evaluar_en_puntos(
    expr_x: sp.Expr,
    x_sym: sp.Symbol,
    puntos: list[tuple[float, float]],
    nombre_expr: str,
) -> list[float]:
    """Evalúa una expresión que depende solo de x en cada x_i de la tabla."""
    fn = sp.lambdify(x_sym, expr_x, modules=["math"])
    valores: list[float] = []
    for xi, _ in puntos:
        try:
            res = fn(xi)
        except Exception as err:
            raise ValueError(
                f"No se pudo evaluar '{nombre_expr}' en x = {xi:g}: {err}"
            ) from err
        if isinstance(res, complex):
            if abs(res.imag) > 1e-12:
                raise ValueError(
                    f"'{nombre_expr}' produce un valor complejo en x = {xi:g}."
                )
            res = res.real
        val = float(res)
        if not math.isfinite(val):
            raise ValueError(
                f"'{nombre_expr}' produce un valor no finito en x = {xi:g}."
            )
        valores.append(val)
    return valores


def _construir_tabla_auxiliar(
    puntos: list[tuple[float, float]],
    x_sym: sp.Symbol,
    phi_0: sp.Expr,
    phis: list[sp.Expr],
) -> dict:
    """Construye las columnas auxiliares, valores por fila y sumatorias (Σ)."""
    xs = [p[0] for p in puntos]
    ys = [p[1] for p in puntos]
    tiene_phi0 = sp.simplify(phi_0) != 0

    columnas: list[dict] = [
        {"titulo": "x", "expr": x_sym, "valores": xs, "suma": sum(xs)},
        {"titulo": "f(x)", "expr": None, "valores": ys, "suma": sum(ys)},
    ]

    if tiene_phi0:
        vals_phi0 = _evaluar_en_puntos(
            phi_0, x_sym, puntos, formatear_expresion(phi_0)
        )
        ys_adj = [yi - p0 for yi, p0 in zip(ys, vals_phi0)]
        columnas.append(
            {
                "titulo": formatear_expresion(phi_0),
                "expr": phi_0,
                "valores": vals_phi0,
                "suma": sum(vals_phi0),
            }
        )
        columnas.append(
            {
                "titulo": "y_adj",
                "expr": None,
                "valores": ys_adj,
                "suma": sum(ys_adj),
            }
        )
    else:
        ys_adj = ys

    etiqueta_y = "y_adj" if tiene_phi0 else "y"
    expresiones_vistas: list[sp.Expr] = [sp.Integer(1), sp.simplify(x_sym)]

    def agregar_columna_expr(expr: sp.Expr) -> None:
        expr_s = sp.simplify(expr)
        if expr_s.is_number:
            return
        if any(sp.simplify(expr_s - vista) == 0 for vista in expresiones_vistas):
            return
        expresiones_vistas.append(expr_s)
        titulo = formatear_expresion(expr_s)
        vals = _evaluar_en_puntos(expr_s, x_sym, puntos, titulo)
        columnas.append(
            {
                "titulo": titulo,
                "expr": expr_s,
                "valores": vals,
                "suma": sum(vals),
            }
        )

    for phi in phis:
        agregar_columna_expr(phi)

    m = len(phis)
    for j in range(m):
        for k in range(j, m):
            agregar_columna_expr(phis[j] * phis[k])

    for phi in phis:
        phi_s = sp.simplify(phi)
        if phi_s == 1:
            continue
        vals_phi = _evaluar_en_puntos(
            phi_s, x_sym, puntos, formatear_expresion(phi_s)
        )
        vals_prod = [vp * ya for vp, ya in zip(vals_phi, ys_adj)]
        titulo_phi = formatear_expresion(phi_s)
        titulo = (
            f"({titulo_phi})*{etiqueta_y}"
            if isinstance(phi_s, sp.Add)
            else f"{titulo_phi}*{etiqueta_y}"
        )
        columnas.append(
            {
                "titulo": titulo,
                "expr": None,
                "valores": vals_prod,
                "suma": sum(vals_prod),
            }
        )

    return {
        "n": len(puntos),
        "tiene_phi0": tiene_phi0,
        "etiqueta_y": etiqueta_y,
        "columnas": columnas,
    }


def _formatear_termino_sumatoria(expr: sp.Expr, n: int) -> str:
    """Formatea un coeficiente simbólico como n o Σ(...)."""
    expr_s = sp.simplify(expr)
    if expr_s == 1:
        return f"{n}"
    if expr_s.is_number:
        return f"{n}*({formatear_expresion(expr_s)})"
    return f"(Σ {formatear_expresion(expr_s)})"


def _formatear_ecuacion_lineal(
    coefs: list[float], rhs: float, nombres: list[str], decimales: int
) -> str:
    """Formatea a_1*p_1 + a_2*p_2 + ... = b con signos limpios."""
    partes: list[str] = []
    for coef, nombre in zip(coefs, nombres):
        val = normalizar_cero(coef)
        if not partes:
            partes.append(f"{val:.{decimales}f}*{nombre}")
        elif val < 0:
            partes.append(f"- {abs(val):.{decimales}f}*{nombre}")
        else:
            partes.append(f"+ {val:.{decimales}f}*{nombre}")
    lhs = " ".join(partes)
    return f"{lhs} = {normalizar_cero(rhs):.{decimales}f}"


def _formatear_derivada_igual_cero(
    coefs: list[float], rhs: float, nombres: list[str], decimales: int
) -> str:
    """Formatea la derivada parcial evaluada: 2*(...) = ... = 0."""
    partes_2: list[str] = []
    for coef, nombre in zip(coefs, nombres):
        val = normalizar_cero(2.0 * coef)
        if not partes_2:
            partes_2.append(f"{val:.{decimales}f}*{nombre}")
        elif val < 0:
            partes_2.append(f"- {abs(val):.{decimales}f}*{nombre}")
        else:
            partes_2.append(f"+ {val:.{decimales}f}*{nombre}")

    const = normalizar_cero(-2.0 * rhs)
    signo_c = "-" if const < 0 else "+"
    return f"{' '.join(partes_2)} {signo_c} {abs(const):.{decimales}f} = 0"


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


def eliminacion_gaussiana_pivoteo(
    matriz: list[list[float]], tol: float = 1e-12
) -> dict:
    """Resuelve el sistema lineal [A | b] mediante eliminación con pivoteo parcial."""
    n = len(matriz)
    a = [[float(val) for val in fila] for fila in matriz]

    for k in range(n):
        fila_pivote = max(range(k, n), key=lambda r: abs(a[r][k]))
        if abs(a[fila_pivote][k]) <= tol:
            for i in range(n):
                if all(abs(a[i][j]) <= tol for j in range(n)) and abs(a[i][n]) > tol:
                    return {"estado": "incompatible", "solucion": None}
            return {"estado": "indeterminada", "solucion": None}

        if fila_pivote != k:
            a[k], a[fila_pivote] = a[fila_pivote], a[k]

        pivote = a[k][k]
        for i in range(k + 1, n):
            factor = a[i][k] / pivote
            a[i][k] = 0.0
            for j in range(k + 1, n + 1):
                a[i][j] -= factor * a[k][j]

    solucion = [0.0] * n
    for i in range(n - 1, -1, -1):
        if abs(a[i][i]) <= tol:
            return {"estado": "indeterminada", "solucion": None}
        suma = sum(a[i][j] * solucion[j] for j in range(i + 1, n))
        solucion[i] = normalizar_cero((a[i][n] - suma) / a[i][i])

    return {"estado": "unica", "solucion": solucion}


def analizar_minimos_cuadrados(
    puntos: list[tuple[float, float]],
    modelo_texto: str,
    decimales: int = 4,
) -> dict:
    """Ejecuta el análisis completo del método de mínimos cuadrados."""
    if not puntos:
        raise ValueError("Debe ingresar al menos un punto en la tabla.")

    expr, x_sym, parametros = parsear_funcion_modelo(modelo_texto)
    n = len(puntos)
    m = len(parametros)
    lineal = es_lineal_en_parametros(expr, parametros)
    nombres_params = [p.name for p in parametros]

    derivadas_parciales = []
    for p in parametros:
        df_dp = sp.simplify(sp.diff(expr, p))
        derivadas_parciales.append(
            {
                "parametro": p,
                "df_dp": df_dp,
                "df_dp_str": formatear_expresion(df_dp),
            }
        )

    if not lineal:
        return {
            "lineal": False,
            "expr": expr,
            "expr_str": formatear_expresion(expr),
            "x_sym": x_sym,
            "parametros": parametros,
            "nombres_params": nombres_params,
            "derivadas_parciales": derivadas_parciales,
            "puntos": puntos,
        }

    phis = [d["df_dp"] for d in derivadas_parciales]
    phi_0 = sp.simplify(expr.subs({p: 0 for p in parametros}))
    tabla_aux = _construir_tabla_auxiliar(puntos, x_sym, phi_0, phis)

    vals_phi = [
        _evaluar_en_puntos(phi, x_sym, puntos, formatear_expresion(phi))
        for phi in phis
    ]
    if sp.simplify(phi_0) != 0:
        vals_phi0 = _evaluar_en_puntos(
            phi_0, x_sym, puntos, formatear_expresion(phi_0)
        )
        ys_adj = [y - p0 for (_, y), p0 in zip(puntos, vals_phi0)]
    else:
        ys_adj = [y for _, y in puntos]

    matriz_a: list[list[float]] = []
    vector_b: list[float] = []
    ecuaciones_simbolicas: list[str] = []
    ecuaciones_numericas: list[str] = []

    for k in range(m):
        fila_a: list[float] = []
        terminos_sim: list[str] = []
        for j in range(m):
            val_kj = sum(vals_phi[k][i] * vals_phi[j][i] for i in range(n))
            fila_a.append(normalizar_cero(val_kj))
            coef_sim = _formatear_termino_sumatoria(phis[k] * phis[j], n)
            terminos_sim.append(f"{coef_sim}*{nombres_params[j]}")

        rhs_k = normalizar_cero(
            sum(vals_phi[k][i] * ys_adj[i] for i in range(n))
        )
        matriz_a.append(fila_a)
        vector_b.append(rhs_k)

        phi_k_s = sp.simplify(phis[k])
        etiqueta_y = "y_i - " + formatear_expresion(phi_0) if sp.simplify(phi_0) != 0 else "y_i"
        if phi_k_s == 1:
            rhs_sim = f"Σ ({etiqueta_y})"
        else:
            rhs_sim = f"Σ ({etiqueta_y})*({formatear_expresion(phi_k_s)})"

        ecuaciones_simbolicas.append(f"{' + '.join(terminos_sim)} = {rhs_sim}")
        ecuaciones_numericas.append(
            _formatear_ecuacion_lineal(fila_a, rhs_k, nombres_params, decimales)
        )
        derivadas_parciales[k]["ecuacion_derivada_cero"] = (
            _formatear_derivada_igual_cero(
                fila_a, rhs_k, nombres_params, decimales
            )
        )

    matriz_ampliada = [
        matriz_a[i] + [vector_b[i]] for i in range(m)
    ]

    resolucion = eliminacion_gaussiana_pivoteo(matriz_ampliada)
    ajuste = None
    if resolucion["estado"] == "unica" and resolucion["solucion"] is not None:
        sustitucion = {
            p: sp.Float(val) for p, val in zip(parametros, resolucion["solucion"])
        }
        expr_ajustada = expr.subs(sustitucion)
        fn_ajustada = sp.lambdify(x_sym, expr_ajustada, modules=["math"])

        filas_ajuste = []
        suma_s = 0.0
        ys = [y for _, y in puntos]
        y_prom = sum(ys) / n
        st = sum((y - y_prom) ** 2 for y in ys)

        for xi, yi in puntos:
            y_est = float(fn_ajustada(xi))
            residuo = yi - y_est
            suma_s += residuo ** 2
            filas_ajuste.append(
                {
                    "x": xi,
                    "y": yi,
                    "y_est": y_est,
                    "residuo": residuo,
                    "residuo_cuad": residuo ** 2,
                }
            )

        r2 = 1.0 - (suma_s / st) if st > 0 else (1.0 if suma_s == 0.0 else None)
        ajuste = {
            "expr_ajustada": expr_ajustada,
            "filas": filas_ajuste,
            "suma_cuadrados": suma_s,
            "ecm": suma_s / n,
            "rmse": math.sqrt(suma_s / n),
            "r2": r2,
        }

    return {
        "lineal": True,
        "expr": expr,
        "expr_str": formatear_expresion(expr),
        "x_sym": x_sym,
        "parametros": parametros,
        "nombres_params": nombres_params,
        "phi_0": phi_0,
        "phis": phis,
        "derivadas_parciales": derivadas_parciales,
        "tabla_auxiliar": tabla_aux,
        "ecuaciones_simbolicas": ecuaciones_simbolicas,
        "ecuaciones_numericas": ecuaciones_numericas,
        "matriz_a": matriz_a,
        "vector_b": vector_b,
        "matriz_ampliada": matriz_ampliada,
        "resolucion": resolucion,
        "ajuste": ajuste,
        "puntos": puntos,
        "decimales": decimales,
    }


def imprimir_resultados(analisis: dict) -> None:
    """Imprime las derivadas parciales, tabla auxiliar y sistema lineal."""
    dec = analisis.get("decimales", 4)
    nombres = analisis["nombres_params"]
    expr_str = analisis["expr_str"]
    n = len(analisis["puntos"])

    print("\n" + "=" * 70)
    print("MÉTODO DE MÍNIMOS CUADRADOS")
    print("=" * 70)
    print(f"Función modelo : f(x) = {expr_str}")
    print(f"Parámetros     : {', '.join(nombres)}")
    print(f"Cantidad datos : n = {n}")

    print("\n=== 1. DERIVADAS PARCIALES ===")
    print(f"S({', '.join(nombres)}) = Σ [ y_i - ({expr_str}) ]^2  (i = 1..{n})")
    for d in analisis["derivadas_parciales"]:
        p_nombre = d["parametro"].name
        df_str = d["df_dp_str"]
        print(f"\nRespecto a '{p_nombre}' (∂f/∂{p_nombre} = {df_str}):")
        print(
            f"  ∂S/∂{p_nombre} = 2 * Σ [ ({expr_str}) - y_i ] * ({df_str}) = 0"
        )
        if "ecuacion_derivada_cero" in d:
            print(f"  Evaluada  : ∂S/∂{p_nombre} = {d['ecuacion_derivada_cero']}")

    if not analisis["lineal"]:
        print(
            "\n[!] Atención: La función ingresada NO es lineal respecto a sus "
            "parámetros."
        )
        print(
            "    Por lo tanto, las derivadas parciales igualadas a cero no forman "
            "un sistema de ecuaciones lineales directo."
        )
        return

    print("\n=== 2. TABLA DE CÁLCULOS AUXILIARES ===")
    tabla = analisis["tabla_auxiliar"]
    cols = tabla["columnas"]
    encabezados = ["i"] + [c["titulo"] for c in cols]

    filas_txt: list[list[str]] = []
    for idx in range(n):
        fila = [str(idx + 1)]
        for c in cols:
            fila.append(f"{normalizar_cero(c['valores'][idx]):.{dec}f}")
        filas_txt.append(fila)

    fila_suma = ["Σ"] + [
        f"{normalizar_cero(c['suma']):.{dec}f}" for c in cols
    ]
    anchos = [
        max(
            len(encabezados[j]),
            *(len(fila[j]) for fila in filas_txt),
            len(fila_suma[j]),
        )
        for j in range(len(encabezados))
    ]

    def formatear_fila(celdas: list[str]) -> str:
        return " | ".join(c.rjust(anchos[j]) for j, c in enumerate(celdas))

    separador = "-+-".join("-" * a for a in anchos)
    print(formatear_fila(encabezados))
    print(separador)
    for fila in filas_txt:
        print(formatear_fila(fila))
    print(separador)
    print(formatear_fila(fila_suma))

    print("\n=== 3. SISTEMA DE ECUACIONES LINEALES RESULTANTE ===")
    print("Ecuaciones normales (forma simbólica con sumatorias):")
    for idx, eq_sim in enumerate(analisis["ecuaciones_simbolicas"], start=1):
        print(f"  ({idx}) {eq_sim}")

    print("\nSistema de ecuaciones lineales (forma numérica):")
    for idx, eq_num in enumerate(analisis["ecuaciones_numericas"], start=1):
        print(f"  ({idx}) {eq_num}")

    print(f"\nMatriz ampliada [A | b] (orden de incógnitas: {', '.join(nombres)}):")
    print(formatear_matriz(analisis["matriz_ampliada"], decimales=dec))

    print("\n=== 4. SOLUCIÓN DEL SISTEMA Y AJUSTE ===")
    res = analisis["resolucion"]
    if res["estado"] == "incompatible":
        print("El sistema resultante es INCOMPATIBLE (sin solución).")
        return
    if res["estado"] == "indeterminada":
        print(
            "El sistema resultante es COMPATIBLE INDETERMINADO (infinitas soluciones; "
            "verifique si faltan puntos o hay dependencia lineal)."
        )
        return

    for nombre, val in zip(nombres, res["solucion"]):
        print(f"  {nombre} = {val:.8g}")

    ajuste = analisis["ajuste"]
    if ajuste is not None:
        terminos_fit = []
        for p, val in zip(analisis["parametros"], res["solucion"]):
            terminos_fit.append((p, val))
        expr_fit = analisis["expr"].subs(
            {p: round(val, 6) for p, val in terminos_fit}
        )
        print(f"\nFunción ajustada: f(x) ≈ {formatear_expresion(expr_fit)}")

        print("\nComparación en los puntos dados:")
        cab = ["i", "x_i", "y_i", "f_ajust(x_i)", "e_i = y_i - f_ajust"]
        comp_rows = []
        for idx, f in enumerate(ajuste["filas"], start=1):
            comp_rows.append(
                [
                    str(idx),
                    f"{normalizar_cero(f['x']):.{dec}f}",
                    f"{normalizar_cero(f['y']):.{dec}f}",
                    f"{normalizar_cero(f['y_est']):.{dec}f}",
                    f"{normalizar_cero(f['residuo']):.{dec}f}",
                ]
            )
        w = [
            max(len(cab[j]), *(len(r[j]) for r in comp_rows))
            for j in range(len(cab))
        ]
        print(" | ".join(cab[j].rjust(w[j]) for j in range(len(cab))))
        print("-+-".join("-" * xw for xw in w))
        for r in comp_rows:
            print(" | ".join(r[j].rjust(w[j]) for j in range(len(cab))))

        print(f"\nSuma de cuadrados de residuos (S) : {ajuste['suma_cuadrados']:.6e}")
        print(f"Error cuadrático medio (ECM)      : {ajuste['ecm']:.6e}")
        print(f"Raíz del ECM (RMSE)               : {ajuste['rmse']:.6e}")
        if ajuste["r2"] is not None:
            print(f"Coeficiente de determinación R^2  : {ajuste['r2']:.6f}")


def leer_tabla_datos() -> list[tuple[float, float]]:
    """Solicita al usuario los puntos (x, f(x)) de la tabla."""
    while True:
        try:
            n = int(input("Ingrese la cantidad de puntos de la tabla (n): ").strip())
            if n <= 0:
                print("Error: n debe ser un entero positivo.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número entero válido.")

    print("\nIngrese cada par 'x f(x)' separado por espacios (ej: 0 1.5 o 1/2 3).")
    puntos: list[tuple[float, float]] = []
    for i in range(n):
        while True:
            entrada = input(f"Punto {i + 1} (x f(x)): ").strip()
            partes = entrada.replace(",", " ").split()
            if len(partes) != 2:
                print(
                    f"Error: se esperaban 2 valores y se ingresaron {len(partes)}."
                )
                continue
            try:
                xi = parsear_valor_numerico(partes[0])
                yi = parsear_valor_numerico(partes[1])
                puntos.append((xi, yi))
                break
            except Exception as err:
                print(f"Error al interpretar los valores: {err}")
    return puntos


def leer_modelo() -> str:
    """Solicita al usuario la función modelo f(x)."""
    print("\nIngrese la función modelo (ejemplos: f(x) = a + bx + ce^x, a*x^2 + bx + c).")
    print("Nota: 'x' es la variable independiente y 'e' es el número de Euler.")
    while True:
        modelo = input("Función modelo: ").strip()
        if not modelo:
            print("Error: debe ingresar una función.")
            continue
        try:
            parsear_funcion_modelo(modelo)
            return modelo
        except Exception as err:
            print(f"Error al interpretar la función: {err}")


def main() -> None:
    """Punto de entrada interactivo del programa."""
    print("=== MÉTODO NUMÉRICO: MÍNIMOS CUADRADOS ===")
    puntos = leer_tabla_datos()
    modelo = leer_modelo()
    try:
        analisis = analizar_minimos_cuadrados(puntos, modelo, decimales=4)
    except Exception as err:
        print(f"\nError en el cálculo: {err}")
        return
    imprimir_resultados(analisis)


if __name__ == "__main__":
    main()
