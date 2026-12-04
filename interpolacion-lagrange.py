"""Método numérico de Interpolación de Lagrange.

A partir de una tabla de n puntos (x_i, y_i) con abscisas x_i distintas:
- Plantea el polinomio interpolante en forma de Lagrange:
      P(x) = Σ_{i=0}^{n-1} y_i * L_i(x)
  donde cada polinomio base es:
      L_i(x) = Π_{j != i} (x - x_j) / (x_i - x_j)
- Construye paso a paso cada polinomio base L_i(x): factores del numerador,
  numerador expandido, cálculo del denominador y forma expandida de L_i(x)
- Muestra la combinación lineal y_i * L_i(x) y la suma término a término
  para obtener el polinomio simplificado P(x) (además de aritmética racional
  exacta con Fraction cuando todos los datos de entrada son racionales)
- Muestra una tabla de verificación en los nodos ingresados
- Ofrece una opción interactiva para evaluar P(x) en cualquier valor de x,
  mostrando paso a paso el cálculo de cada L_i(x) y la suma ponderada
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
    """Devuelve la representación legible de un polinomio dado sus coeficientes [a_0, a_1, ...]."""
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


def _formatear_factor_x_menos(raiz: float, raiz_exacta: Fraction | None = None) -> str:
    """Formatea '(x - r)' con signo limpio."""
    if raiz_exacta is not None:
        if raiz_exacta == 0:
            return "x"
        if raiz_exacta < 0:
            return f"(x + {formatear_fraccion(abs(raiz_exacta))})"
        return f"(x - {formatear_fraccion(raiz_exacta)})"

    r = normalizar_cero(raiz)
    if abs(r) <= 1e-13:
        return "x"
    if r < 0:
        return f"(x + {formatear_numero(abs(r))})"
    return f"(x - {formatear_numero(r)})"


def _formatear_resta(
    a: float,
    b: float,
    a_exacto: Fraction | None = None,
    b_exacto: Fraction | None = None,
) -> str:
    """Formatea '(a - b)' dejando visible la sustitución si b es negativo."""
    if a_exacto is not None and b_exacto is not None:
        a_txt = formatear_fraccion(a_exacto)
        b_txt = formatear_fraccion(b_exacto)
        b_env = f"({b_txt})" if b_exacto < 0 or b_exacto.denominator != 1 else b_txt
        return f"({a_txt} - {b_env})"

    a_txt = formatear_numero(a)
    b_txt = formatear_numero(b)
    b_env = f"({b_txt})" if b < 0 else b_txt
    return f"({a_txt} - {b_env})"


def _multiplicar_por_lineal(coefs: list[float], raiz: float) -> list[float]:
    """Multiplica el polinomio coefs[0] + coefs[1]*x + ... por (x - raiz)."""
    res = [0.0] * (len(coefs) + 1)
    for k, c in enumerate(coefs):
        res[k] = normalizar_cero(res[k] - raiz * c)
        res[k + 1] = normalizar_cero(res[k + 1] + c)
    return res


def _multiplicar_por_lineal_exacto(
    coefs: list[Fraction], raiz: Fraction
) -> list[Fraction]:
    """Multiplica exactamente un polinomio en Fraction por (x - raiz)."""
    res = [Fraction(0)] * (len(coefs) + 1)
    for k, c in enumerate(coefs):
        res[k] -= raiz * c
        res[k + 1] += c
    return res


def _construir_polinomio_base(
    i: int,
    puntos: list[tuple[float, float]],
    puntos_exactos: list[tuple[Fraction, Fraction]] | None = None,
) -> dict:
    """Construye paso a paso el i-ésimo polinomio base de Lagrange L_i(x)."""
    n = len(puntos)
    x_i, y_i = puntos[i]
    x_i_ex = puntos_exactos[i][0] if puntos_exactos is not None else None
    y_i_ex = puntos_exactos[i][1] if puntos_exactos is not None else None

    if n == 1:
        coefs_l = [1.0]
        coefs_l_ex = [Fraction(1)] if puntos_exactos is not None else None
        coefs_pond = [normalizar_cero(y_i)]
        coefs_pond_ex = [y_i_ex] if y_i_ex is not None else None
        return {
            "i": i,
            "x_i": x_i,
            "y_i": y_i,
            "x_i_exacto": x_i_ex,
            "y_i_exacto": y_i_ex,
            "factores_num_str": "1",
            "factores_den_str": "1",
            "formula_simbolica": "1",
            "numerador_coefs": [1.0],
            "numerador_coefs_exactos": coefs_l_ex,
            "numerador_str": "1",
            "denominador": 1.0,
            "denominador_exacto": Fraction(1) if puntos_exactos is not None else None,
            "coefs": coefs_l,
            "coefs_exactos": coefs_l_ex,
            "polinomio_str": "1",
            "polinomio_exacto_str": "1" if coefs_l_ex is not None else None,
            "ponderado_coefs": coefs_pond,
            "ponderado_coefs_exactos": coefs_pond_ex,
            "ponderado_str": formatear_polinomio(coefs_pond),
            "ponderado_exacto_str": (
                formatear_polinomio(coefs_pond, coeficientes_exactos=coefs_pond_ex)
                if coefs_pond_ex is not None
                else None
            ),
        }

    factores_num_txt: list[str] = []
    factores_den_txt: list[str] = []
    num_coefs = [1.0]
    den_val = 1.0

    num_coefs_ex: list[Fraction] | None = (
        [Fraction(1)] if puntos_exactos is not None else None
    )
    den_val_ex: Fraction | None = (
        Fraction(1) if puntos_exactos is not None else None
    )

    for j in range(n):
        if j == i:
            continue
        x_j = puntos[j][0]
        x_j_ex = puntos_exactos[j][0] if puntos_exactos is not None else None

        factores_num_txt.append(_formatear_factor_x_menos(x_j, x_j_ex))
        factores_den_txt.append(_formatear_resta(x_i, x_j, x_i_ex, x_j_ex))

        num_coefs = _multiplicar_por_lineal(num_coefs, x_j)
        den_val *= (x_i - x_j)

        if num_coefs_ex is not None and den_val_ex is not None and x_i_ex is not None and x_j_ex is not None:
            num_coefs_ex = _multiplicar_por_lineal_exacto(num_coefs_ex, x_j_ex)
            den_val_ex *= (x_i_ex - x_j_ex)

    den_val = normalizar_cero(den_val)
    coefs_l = [normalizar_cero(c / den_val) for c in num_coefs]
    coefs_l_ex: list[Fraction] | None = (
        [c / den_val_ex for c in num_coefs_ex]
        if num_coefs_ex is not None and den_val_ex is not None
        else None
    )

    coefs_pond = [normalizar_cero(y_i * c) for c in coefs_l]
    coefs_pond_ex: list[Fraction] | None = (
        [y_i_ex * c for c in coefs_l_ex]
        if coefs_l_ex is not None and y_i_ex is not None
        else None
    )

    num_expr = " * ".join(factores_num_txt)
    den_expr = " * ".join(factores_den_txt)

    return {
        "i": i,
        "x_i": x_i,
        "y_i": y_i,
        "x_i_exacto": x_i_ex,
        "y_i_exacto": y_i_ex,
        "factores_num_str": num_expr,
        "factores_den_str": den_expr,
        "formula_simbolica": f"[ {num_expr} ] / [ {den_expr} ]",
        "numerador_coefs": num_coefs,
        "numerador_coefs_exactos": num_coefs_ex,
        "numerador_str": formatear_polinomio(num_coefs, coeficientes_exactos=num_coefs_ex),
        "denominador": den_val,
        "denominador_exacto": den_val_ex,
        "coefs": coefs_l,
        "coefs_exactos": coefs_l_ex,
        "polinomio_str": formatear_polinomio(coefs_l),
        "polinomio_exacto_str": (
            formatear_polinomio(coefs_l, coeficientes_exactos=coefs_l_ex)
            if coefs_l_ex is not None
            else None
        ),
        "ponderado_coefs": coefs_pond,
        "ponderado_coefs_exactos": coefs_pond_ex,
        "ponderado_str": formatear_polinomio(coefs_pond),
        "ponderado_exacto_str": (
            formatear_polinomio(coefs_pond, coeficientes_exactos=coefs_pond_ex)
            if coefs_pond_ex is not None
            else None
        ),
    }


def evaluar_polinomio_coefs(
    coeficientes: list[float],
    x_eval: float,
) -> float:
    """Evalúa un polinomio mediante el método de Horner."""
    acum = 0.0
    for c in reversed(coeficientes):
        acum = acum * x_eval + c
    return normalizar_cero(acum, tol=1e-15)


def evaluar_lagrange(
    resultado: dict,
    x_eval: float,
    x_exacto: Fraction | None = None,
) -> dict:
    """Evalúa P(x_eval) usando la forma de Lagrange Σ y_i * L_i(x_eval) paso a paso."""
    puntos = resultado["puntos"]
    puntos_ex = resultado["puntos_exactos"]
    n = resultado["n"]

    pasos_bases: list[dict] = []
    suma_total = 0.0
    suma_exacta: Fraction | None = (
        Fraction(0) if puntos_ex is not None and x_exacto is not None else None
    )

    for i in range(n):
        x_i, y_i = puntos[i]
        x_i_ex = puntos_ex[i][0] if puntos_ex is not None else None
        y_i_ex = puntos_ex[i][1] if puntos_ex is not None else None

        if n == 1:
            l_val = 1.0
            l_ex = Fraction(1) if suma_exacta is not None else None
            num_val = 1.0
            den_val = 1.0
            num_sust = "1"
            den_sust = "1"
        else:
            num_val = 1.0
            den_val = 1.0
            num_factores: list[str] = []
            den_factores: list[str] = []
            l_ex = Fraction(1) if suma_exacta is not None else None

            for j in range(n):
                if j == i:
                    continue
                x_j = puntos[j][0]
                x_j_ex = puntos_ex[j][0] if puntos_ex is not None else None

                num_val *= (x_eval - x_j)
                den_val *= (x_i - x_j)
                num_factores.append(_formatear_resta(x_eval, x_j, x_exacto, x_j_ex))
                den_factores.append(_formatear_resta(x_i, x_j, x_i_ex, x_j_ex))

                if l_ex is not None and x_exacto is not None and x_i_ex is not None and x_j_ex is not None:
                    l_ex *= (x_exacto - x_j_ex) / (x_i_ex - x_j_ex)

            num_val = normalizar_cero(num_val)
            den_val = normalizar_cero(den_val)
            l_val = normalizar_cero(num_val / den_val, tol=1e-15)
            num_sust = " * ".join(num_factores)
            den_sust = " * ".join(den_factores)

        aporte = normalizar_cero(y_i * l_val, tol=1e-15)
        suma_total = normalizar_cero(suma_total + aporte, tol=1e-15)

        aporte_ex: Fraction | None = None
        if suma_exacta is not None and y_i_ex is not None and l_ex is not None:
            aporte_ex = y_i_ex * l_ex
            suma_exacta += aporte_ex

        pasos_bases.append(
            {
                "i": i,
                "x_i": x_i,
                "y_i": y_i,
                "num_sust": num_sust,
                "den_sust": den_sust,
                "numerador": num_val,
                "denominador": den_val,
                "l_val": l_val,
                "l_exacto": l_ex,
                "aporte": aporte,
                "aporte_exacto": aporte_ex,
            }
        )

    return {
        "x": x_eval,
        "x_exacto": x_exacto,
        "pasos_bases": pasos_bases,
        "resultado": suma_total,
        "resultado_exacto": suma_exacta,
    }


def interpolar_lagrange(
    puntos: list[tuple[float, float]],
    puntos_exactos: list[tuple[Fraction, Fraction]] | None = None,
) -> dict:
    """Ejecuta el proceso completo de interpolación por el método de Lagrange."""
    validar_puntos(puntos)
    n = len(puntos)
    grado = n - 1

    bases = [
        _construir_polinomio_base(i, puntos, puntos_exactos=puntos_exactos)
        for i in range(n)
    ]

    coefs = [0.0] * n
    coefs_exactos: list[Fraction] | None = (
        [Fraction(0)] * n if puntos_exactos is not None else None
    )

    for b in bases:
        for k in range(n):
            coefs[k] = normalizar_cero(coefs[k] + b["ponderado_coefs"][k], tol=1e-13)
            if coefs_exactos is not None and b["ponderado_coefs_exactos"] is not None:
                coefs_exactos[k] += b["ponderado_coefs_exactos"][k]

    partes_forma_lagrange: list[str] = []
    for b in bases:
        y_i = b["y_i"]
        y_txt = formatear_numero(y_i)
        l_txt = b["formula_simbolica"] if n > 1 else "1"
        if not partes_forma_lagrange:
            partes_forma_lagrange.append(f"({y_txt}) * {l_txt}")
        else:
            partes_forma_lagrange.append(f"+ ({y_txt}) * {l_txt}")

    verificacion: list[dict] = []
    max_error_nodos = 0.0
    for idx, (xi, yi) in enumerate(puntos):
        ev = evaluar_lagrange(
            {"puntos": puntos, "puntos_exactos": puntos_exactos, "n": n},
            xi,
        )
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
        "n": n,
        "grado": grado,
        "bases": bases,
        "forma_lagrange_str": " ".join(partes_forma_lagrange),
        "coeficientes": coefs,
        "coeficientes_exactos": coefs_exactos,
        "polinomio_str": formatear_polinomio(coefs, orden_descendente=True),
        "polinomio_asc_str": formatear_polinomio(coefs, orden_descendente=False),
        "polinomio_exacto_str": (
            formatear_polinomio(
                coefs, coeficientes_exactos=coefs_exactos, orden_descendente=True
            )
            if coefs_exactos is not None
            else None
        ),
        "verificacion": verificacion,
        "max_error_nodos": max_error_nodos,
    }


def imprimir_construccion_y_resultado(resultado: dict) -> None:
    """Imprime el paso a paso completo de la interpolación de Lagrange y el resultado."""
    n = resultado["n"]
    grado = resultado["grado"]
    bases = resultado["bases"]
    coefs = resultado["coeficientes"]
    coefs_ex = resultado["coeficientes_exactos"]

    print("\n" + "=" * 72)
    print("MÉTODO NUMÉRICO: INTERPOLACIÓN DE LAGRANGE")
    print("=" * 72)
    print(f"Cantidad de puntos : n = {n}")
    print(f"Grado máximo       : n - 1 = {grado}")
    print(f"Fórmula general    : P(x) = Σ_{{i=0}}^{{{grado}}} y_i * L_i(x)")
    if n > 1:
        print("                     L_i(x) = Π_{j != i} (x - x_j) / (x_i - x_j)")

    print("\n--- Puntos ingresados ---")
    for i, (xi, yi) in enumerate(resultado["puntos"]):
        print(f"  (x_{i}, y_{i}) = ({formatear_numero(xi)}, {formatear_numero(yi)})")

    print("\n=== PASO 1: CONSTRUCCIÓN DE LOS POLINOMIOS BASE L_i(x) ===")
    for b in bases:
        i = b["i"]
        print(f"\n--- Polinomio base L_{i}(x) (para x_{i} = {formatear_numero(b['x_i'])}) ---")
        if n == 1:
            print("  Con 1 solo punto, L_0(x) = 1")
            continue

        print(f"  Fórmula      : L_{i}(x) = {b['formula_simbolica']}")
        print(f"  Numerador    : {b['factores_num_str']} = {b['numerador_str']}")
        den_ex = b["denominador_exacto"]
        den_extra = (
            f"  (exacto: {formatear_fraccion(den_ex)})"
            if den_ex is not None and den_ex.denominator != 1
            else ""
        )
        print(
            f"  Denominador  : {b['factores_den_str']} = "
            f"{formatear_numero(b['denominador'])}{den_extra}"
        )
        print(f"  Expandido    : L_{i}(x) = {b['polinomio_str']}")
        if b["polinomio_exacto_str"] is not None and b["polinomio_exacto_str"] != b["polinomio_str"]:
            print(f"  Forma exacta : L_{i}(x) = {b['polinomio_exacto_str']}")

    print("\n=== PASO 2: COMBINACIÓN LINEAL P(x) = Σ y_i * L_i(x) ===")
    print("Forma de Lagrange (sustituida):")
    sumandos_sim = " + ".join(
        f"({formatear_numero(b['y_i'])})*L_{b['i']}(x)" for b in bases
    )
    print(f"  P(x) = {sumandos_sim}")

    print("\nDesarrollo de cada término y_i * L_i(x):")
    for b in bases:
        i = b["i"]
        y_txt = formatear_numero(b["y_i"])
        if abs(b["y_i"]) <= 1e-13:
            print(f"  y_{i} * L_{i}(x) = 0 * ({b['polinomio_str']}) = 0")
        else:
            extra = (
                f"  [exacto: {b['ponderado_exacto_str']}]"
                if b["ponderado_exacto_str"] is not None
                and b["ponderado_exacto_str"] != b["ponderado_str"]
                else ""
            )
            print(
                f"  y_{i} * L_{i}(x) = ({y_txt}) * ({b['polinomio_str']}) = "
                f"{b['ponderado_str']}{extra}"
            )

    print("\nSuma de coeficientes por potencia:")
    for k in range(grado, -1, -1):
        terminos_k = [
            f"({formatear_numero(b['ponderado_coefs'][k])})"
            for b in bases
        ]
        pot_label = _formatear_potencia_x(k) or "término ind."
        print(f"  Coef. {pot_label:12s}: {' + '.join(terminos_k)} = {formatear_numero(coefs[k])}")

    print("\n" + "=" * 72)
    print("RESULTADO: POLINOMIO INTERPOLANTE DE LAGRANGE")
    print("=" * 72)
    print(f"\nForma de Lagrange            : P(x) = {resultado['forma_lagrange_str']}")
    print(f"Polinomio (orden descendente): P(x) = {resultado['polinomio_str']}")
    print(f"Polinomio (orden ascendente) : P(x) = {resultado['polinomio_asc_str']}")
    if (
        resultado["polinomio_exacto_str"] is not None
        and resultado["polinomio_exacto_str"] != resultado["polinomio_str"]
    ):
        print(f"Polinomio (forma exacta)     : P(x) = {resultado['polinomio_exacto_str']}")

    print("\nCoeficientes de la forma estándar:")
    for k, val in enumerate(coefs):
        extra = (
            f"  (exacto: {formatear_fraccion(coefs_ex[k])})"
            if coefs_ex is not None
            else ""
        )
        print(f"  a_{k} = {val:.10g}{extra}")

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
    """Imprime paso a paso la evaluación de P(x) usando la fórmula de Lagrange."""
    x_txt = formatear_numero(ev["x"])
    pasos = ev["pasos_bases"]

    print(f"\n--- Evaluación de P({x_txt}) mediante Lagrange ---")
    for p in pasos:
        i = p["i"]
        l_ex = p["l_exacto"]
        l_extra = (
            f"  (exacto: {formatear_fraccion(l_ex)})"
            if l_ex is not None and l_ex.denominator != 1
            else ""
        )
        if len(pasos) == 1:
            print(f"  L_{i}({x_txt}) = 1")
        else:
            print(
                f"  L_{i}({x_txt}) = [ {p['num_sust']} ] / [ {p['den_sust']} ] "
                f"= {formatear_numero(p['numerador'])} / {formatear_numero(p['denominador'])} "
                f"= {p['l_val']:.10g}{l_extra}"
            )

    print("\nCombinación lineal:")
    sumandos = [
        f"({formatear_numero(p['y_i'])})*({p['l_val']:.8g})"
        for p in pasos
    ]
    aportes = [f"({p['aporte']:.10g})" for p in pasos]
    print(f"  P({x_txt}) = {' + '.join(sumandos)}")
    print(f"  P({x_txt}) = {' + '.join(aportes)}")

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
    """Menú interactivo para evaluar el polinomio de Lagrange en distintos valores."""
    print("\n" + "=" * 72)
    print("EVALUACIÓN DEL POLINOMIO DE LAGRANGE")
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

        ev = evaluar_lagrange(resultado, x_val, x_exacto=x_frac)
        imprimir_evaluacion(ev, valor_real=valor_real)


def main() -> None:
    """Punto de entrada interactivo del programa."""
    print("=== MÉTODO NUMÉRICO: INTERPOLACIÓN DE LAGRANGE ===")
    puntos, puntos_exactos = leer_puntos()
    try:
        resultado = interpolar_lagrange(puntos, puntos_exactos=puntos_exactos)
    except Exception as err:
        print(f"\nError al construir el polinomio de Lagrange: {err}")
        return

    imprimir_construccion_y_resultado(resultado)
    menu_evaluacion(resultado)


if __name__ == "__main__":
    main()
