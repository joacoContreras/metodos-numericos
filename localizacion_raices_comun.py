"""Utilidades compartidas para los métodos numéricos de localización de raíces.

Provee:
- Parseo seguro y evaluación escalar/vectorial de funciones f(x) (SymPy + math/numpy)
- Derivación simbólica automática f'(x)
- Cálculo de raíz exacta de referencia (vía usuario o SymPy con 50 dígitos)
- Cálculo uniforme de errores: absoluto iterativo, porcentual iterativo, exacto y
  exacto porcentual
- Lectura interactiva validada de expresiones, intervalos, valores iniciales y parámetros
- Impresión de tabla de iteraciones y resultados finales
- Generación de gráficos multipanel (función/geometría, convergencia y errores)
"""

from __future__ import annotations

import os
import re
import tempfile

# Evita advertencias cuando ~/.config/matplotlib no tiene permisos de escritura.
if "MPLCONFIGDIR" not in os.environ:
    _cfg_dir = os.path.join(os.path.expanduser("~"), ".config", "matplotlib")
    if not (os.path.isdir(_cfg_dir) and os.access(_cfg_dir, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

import math
from typing import Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


TOL_DEFECTO = 1e-6
MAX_ITER_DEFECTO = 100
TOL_CERO = 1e-15
UMBRAL_DIVERGENCIA = 1e15

_SIMBOLO_X = sp.Symbol("x", real=True)

_DICT_LOCAL: dict[str, object] = {
    "x": _SIMBOLO_X,
    "X": _SIMBOLO_X,
    "e": sp.E,
    "E": sp.E,
    "pi": sp.pi,
    "PI": sp.pi,
    "sin": sp.sin,
    "sen": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "tg": sp.tan,
    "asin": sp.asin,
    "arcsin": sp.asin,
    "arcsen": sp.asin,
    "acos": sp.acos,
    "arccos": sp.acos,
    "atan": sp.atan,
    "arctan": sp.atan,
    "arctg": sp.atan,
    "sinh": sp.sinh,
    "senh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "tgh": sp.tanh,
    "exp": sp.exp,
    "ln": sp.log,
    "log": sp.log,
    "log10": lambda v: sp.log(v, 10),
    "sqrt": sp.sqrt,
    "raiz": sp.sqrt,
    "abs": sp.Abs,
}

_DICT_GLOBAL_SYMPY: dict[str, object] = {
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
}

_TRANSFORMACIONES = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_IDENTIFICADORES_PERMITIDOS = set(_DICT_LOCAL.keys()) | {
    "e",
    "E",
}
_REGEX_IDENTIFICADOR = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_REGEX_CARACTERES = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s]+$")


class FuncionMatematica:
    """Representa una función simbólica y numérica de una variable real x."""

    def __init__(self, texto_original: str, expr: sp.Expr) -> None:
        self.texto_original = texto_original
        self.expr = expr
        self._fn_numpy = sp.lambdify(_SIMBOLO_X, expr, modules=["numpy"])

    def __call__(self, x_val: float) -> float:
        """Evalúa f(x) de forma escalar lanzando ValueError si está indefinida."""
        return self.evaluar(x_val)

    def evaluar(self, x_val: float) -> float:
        """Evalúa f(x) en un punto real y verifica que el resultado sea finito real."""
        try:
            with np.errstate(all="ignore"):
                res = self._fn_numpy(float(x_val))
            if isinstance(res, complex) or isinstance(res, np.complexfloating):
                if abs(res.imag) > 1e-12:
                    raise ValueError(f"f({x_val:g}) produce un valor complejo ({res}).")
                val = float(res.real)
            else:
                val = float(res)
        except ValueError:
            raise
        except Exception:
            try:
                val_sp = self.expr.subs(_SIMBOLO_X, sp.Float(x_val)).evalf(30)
                if not val_sp.is_real:
                    raise ValueError(f"f({x_val:g}) no es un número real.")
                val = float(val_sp)
            except Exception as err:
                raise ValueError(f"No se pudo evaluar la función en x = {x_val:g}: {err}") from err

        if not math.isfinite(val):
            raise ValueError(f"La función no es finita en x = {x_val:g} (posible asíntota o dominio inválido).")
        return normalizar_cero(val)

    def evaluar_vector(self, xs: np.ndarray) -> np.ndarray:
        """Evalúa f(x) sobre un arreglo de NumPy devolviendo NaN en puntos inválidos."""
        ys = np.full(xs.shape, np.nan, dtype=float)
        try:
            with np.errstate(all="ignore"):
                bruto = self._fn_numpy(xs)
            arr = np.asarray(bruto)
            if arr.ndim == 0:
                arr = np.full(xs.shape, arr.item())
            if np.iscomplexobj(arr):
                mascara_real = np.abs(np.imag(arr)) < 1e-12
                ys[mascara_real] = np.real(arr[mascara_real]).astype(float)
            else:
                ys = arr.astype(float)
            ys[~np.isfinite(ys)] = np.nan
            return ys
        except Exception:
            for idx, xv in enumerate(xs):
                try:
                    ys[idx] = self.evaluar(float(xv))
                except ValueError:
                    ys[idx] = np.nan
            return ys

    def derivar(self) -> "FuncionMatematica":
        """Retorna la derivada simbólica f'(x) como FuncionMatematica."""
        deriv_expr = sp.simplify(sp.diff(self.expr, _SIMBOLO_X))
        return FuncionMatematica(formatear_expr_sympy(deriv_expr), deriv_expr)

    def como_texto(self) -> str:
        """Devuelve una representación legible de la expresión simbólica."""
        return formatear_expr_sympy(self.expr)

    def como_latex(self) -> str:
        """Devuelve la expresión formateada en LaTeX para etiquetas de Matplotlib."""
        return sp.latex(self.expr)


def normalizar_cero(valor: float, tol: float = 1e-15) -> float:
    """Evita mostrar -0.0 o residuos menores que tol."""
    return 0.0 if abs(valor) < tol else valor


def formatear_expr_sympy(expr: sp.Expr) -> str:
    """Convierte una expresión de SymPy en texto legible con '^' en vez de '**'."""
    return str(expr).replace("**", "^").replace("Abs(", "abs(")


def formatear_numero(valor: float | None, decimales: int = 8) -> str:
    """Formatea un número real de manera clara y compacta."""
    if valor is None:
        return "-"
    val = normalizar_cero(valor)
    if abs(val) >= 1e6 or (0.0 < abs(val) < 1e-4):
        return f"{val:.{max(4, decimales - 2)}e}"
    return f"{val:.{decimales}f}"


def _validar_texto_expresion(texto: str, permitir_x: bool = True) -> str:
    """Valida caracteres e identificadores de una expresión matemática antes de parsearla."""
    limpio = texto.strip()
    if not limpio:
        raise ValueError("La expresión está vacía.")

    # Permite coma decimal en números (ej: 1,5) sin afectar argumentos inexistentes.
    limpio = limpio.replace(",", ".")
    if not _REGEX_CARACTERES.match(limpio):
        raise ValueError("La expresión contiene caracteres no permitidos.")
    if "__" in limpio:
        raise ValueError("Identificador no permitido en la expresión.")

    for ident in _REGEX_IDENTIFICADOR.findall(limpio):
        # Si viene seguido de dígito o variable por multiplicación implícita, e.g. 'sen' vs '2x'
        if ident in _IDENTIFICADORES_PERMITIDOS:
            if not permitir_x and ident.lower() == "x":
                raise ValueError("No se permite la variable 'x' en un valor numérico constante.")
            continue
        # Soporta notación científica como 1e-5 o 2E3 donde 'e5' no aplica, pero 'e' aislado sí.
        if re.fullmatch(r"[eE]", ident):
            continue
        raise ValueError(
            f"Identificador o función no reconocida: '{ident}'. "
            "Use 'x' como variable y funciones como sin/sen, cos, tan/tg, exp, ln, log10, sqrt/raiz, abs."
        )
    return limpio


def parsear_funcion(texto: str) -> FuncionMatematica:
    """Parsea de forma segura una expresión en 'x' a FuncionMatematica."""
    limpio = _validar_texto_expresion(texto, permitir_x=True)
    # Normaliza exponenciales como e^-x -> e^(-x) para mayor comodidad
    limpio_norm = re.sub(r"\^\s*-\s*([A-Za-z0-9_.]+)", r"^(-\1)", limpio)

    try:
        expr = parse_expr(
            limpio_norm,
            local_dict=_DICT_LOCAL,
            global_dict=_DICT_GLOBAL_SYMPY,
            transformations=_TRANSFORMACIONES,
        )
    except Exception as err:
        raise ValueError(f"Sintaxis matemática inválida en '{texto}': {err}") from err

    if not isinstance(expr, sp.Basic):
        raise ValueError(f"No se pudo interpretar '{texto}' como expresión matemática.")

    simbolos = expr.free_symbols
    if simbolos - {_SIMBOLO_X}:
        extras = ", ".join(sorted(str(s) for s in (simbolos - {_SIMBOLO_X})))
        raise ValueError(f"Solo se permite la variable 'x' (se encontró: {extras}).")

    return FuncionMatematica(texto.strip(), sp.sympify(expr))


def parsear_numero(texto: str) -> float:
    """Parsea una constante numérica (entero, decimal, fracción o expresión con pi/e)."""
    limpio = _validar_texto_expresion(texto, permitir_x=False)
    limpio_norm = re.sub(r"\^\s*-\s*([A-Za-z0-9_.]+)", r"^(-\1)", limpio)
    try:
        expr = parse_expr(
            limpio_norm,
            local_dict=_DICT_LOCAL,
            global_dict=_DICT_GLOBAL_SYMPY,
            transformations=_TRANSFORMACIONES,
        )
        if expr.free_symbols:
            raise ValueError("El valor numérico no puede depender de variables.")
        val_sp = expr.evalf(30)
        if not val_sp.is_real:
            raise ValueError("El valor ingresado no es un número real.")
        val = float(val_sp)
    except ValueError:
        raise
    except Exception as err:
        raise ValueError(f"No se pudo interpretar el número '{texto}': {err}") from err

    if not math.isfinite(val):
        raise ValueError(f"El valor '{texto}' no es un número finito.")
    return normalizar_cero(val)


def calcular_error_absoluto(x_actual: float, x_anterior: float | None) -> float | None:
    """Calcula el error absoluto iterativo |x_k - x_{k-1}|."""
    if x_anterior is None:
        return None
    return abs(x_actual - x_anterior)


def calcular_error_porcentual(x_actual: float, x_anterior: float | None) -> float | None:
    """Calcula el error relativo porcentual iterativo |x_k - x_{k-1}| / |x_k| * 100."""
    if x_anterior is None:
        return None
    diff = abs(x_actual - x_anterior)
    if x_actual != 0.0:
        return (diff / abs(x_actual)) * 100.0
    return 0.0 if diff == 0.0 else None


def calcular_error_exacto(
    aproximacion: float, raiz_exacta: float | None
) -> tuple[float | None, float | None]:
    """Calcula (error_exacto_absoluto, error_exacto_porcentual) respecto a raiz_exacta."""
    if raiz_exacta is None:
        return None, None
    err_abs = abs(raiz_exacta - aproximacion)
    if raiz_exacta != 0.0:
        err_pct: float | None = (err_abs / abs(raiz_exacta)) * 100.0
    elif err_abs == 0.0:
        err_pct = 0.0
    else:
        err_pct = None
    return err_abs, err_pct


def calcular_raiz_exacta_referencia(
    func: FuncionMatematica,
    aprox: float | None,
    intervalo: tuple[float, float] | None = None,
) -> tuple[float | None, str]:
    """Obtiene una raíz exacta de referencia de alta precisión mediante SymPy.

    Retorna (raiz_referencia, descripcion_fuente).
    """
    semillas: list[float] = []
    if aprox is not None and math.isfinite(aprox):
        semillas.append(aprox)
    if intervalo is not None:
        a, b = intervalo
        semillas.append(0.5 * (a + b))

    # 1. Intentar nsolve con 50 dígitos de precisión cerca de la solución encontrada
    for semilla in semillas:
        try:
            sol_mp = sp.nsolve(func.expr, _SIMBOLO_X, sp.Float(semilla), prec=50, tol=1e-40)
            if getattr(sol_mp, "is_real", True):
                sol_f = float(sp.re(sol_mp))
                im_f = float(sp.im(sol_mp))
                if abs(im_f) < 1e-20 and math.isfinite(sol_f):
                    if intervalo is not None:
                        a, b = min(intervalo), max(intervalo)
                        margen = max(1e-9, 0.05 * (b - a))
                        if not (a - margen <= sol_f <= b + margen):
                            continue
                    if abs(func.evaluar(sol_f)) < 1e-7:
                        return normalizar_cero(sol_f), "calculada con alta precisión (SymPy, 50 dígitos)"
        except Exception:
            pass

    # 2. Respaldo por bisección de alta precisión si hay cambio de signo en el intervalo
    if intervalo is not None:
        lo, hi = min(intervalo), max(intervalo)
        try:
            flo = func.evaluar(lo)
            fhi = func.evaluar(hi)
            if flo == 0.0:
                return lo, "calculada exactamente en el extremo del intervalo"
            if fhi == 0.0:
                return hi, "calculada exactamente en el extremo del intervalo"
            if flo * fhi < 0.0:
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    if mid == lo or mid == hi:
                        break
                    fmid = func.evaluar(mid)
                    if fmid == 0.0:
                        lo = hi = mid
                        break
                    if flo * fmid < 0.0:
                        hi = mid
                        fhi = fmid
                    else:
                        lo = mid
                        flo = fmid
                return normalizar_cero(0.5 * (lo + hi)), "calculada con bisección de precisión de máquina"
        except Exception:
            pass

    return None, "no disponible (no se pudo determinar referencia exacta)"


def enriquecer_historial_errores(
    historial: list[dict], raiz_exacta: float | None
) -> None:
    """Agrega error_exacto y error_exacto_pct a cada registro del historial."""
    for reg in historial:
        xr = reg.get("xr")
        if xr is not None and math.isfinite(xr):
            err_ex, err_ex_pct = calcular_error_exacto(xr, raiz_exacta)
        else:
            err_ex, err_ex_pct = None, None
        reg["error_exacto"] = err_ex
        reg["error_exacto_pct"] = err_ex_pct


def completar_errores_exactos(
    func: FuncionMatematica,
    resultado: dict,
    raiz_exacta_usuario: float | None = None,
    intervalo: tuple[float, float] | None = None,
) -> None:
    """Determina la raíz exacta de referencia y completa los errores exactos en resultado."""
    raiz = resultado.get("raiz")
    if raiz_exacta_usuario is not None:
        raiz_ex = raiz_exacta_usuario
        fuente = "ingresada por el usuario"
    elif raiz is not None and math.isfinite(raiz):
        raiz_ex, fuente = calcular_raiz_exacta_referencia(func, raiz, intervalo=intervalo)
    else:
        raiz_ex, fuente = None, "no disponible"

    resultado["raiz_exacta"] = raiz_ex
    resultado["fuente_raiz_exacta"] = fuente
    enriquecer_historial_errores(resultado.get("historial", []), raiz_ex)

    if raiz is not None and math.isfinite(raiz) and raiz_ex is not None:
        err_ex, err_ex_pct = calcular_error_exacto(raiz, raiz_ex)
    else:
        err_ex, err_ex_pct = None, None
    resultado["error_exacto"] = err_ex
    resultado["error_exacto_pct"] = err_ex_pct


def imprimir_resumen_iteraciones(historial: list[dict], max_filas: int = 30) -> None:
    """Imprime una tabla resumida de las iteraciones realizadas."""
    if not historial:
        return

    print("\n--- Tabla resumen de iteraciones ---")
    encabezado = (
        f"{'Iter':>4} | {'x_r':>14} | {'f(x_r)':>13} | "
        f"{'Err. Abs.':>12} | {'Err. %':>12} | {'Err. Exacto':>12}"
    )
    print(encabezado)
    print("-" * len(encabezado))

    indices = list(range(len(historial)))
    if len(historial) > max_filas:
        indices = list(range(10)) + [-1] + list(range(len(historial) - 10, len(historial)))

    for idx in indices:
        if idx == -1:
            print("  ...  (iteraciones intermedias omitidas)  ...")
            continue
        r = historial[idx]
        k = r["iteracion"]
        xr = f"{r['xr']:.8f}" if r.get("xr") is not None else "-"
        fxr = f"{r['fxr']:.4e}" if r.get("fxr") is not None else "-"
        ea = f"{r['error_absoluto']:.4e}" if r.get("error_absoluto") is not None else "-"
        ep = f"{r['error_porcentual']:.4e}%" if r.get("error_porcentual") is not None else "-"
        ee = f"{r['error_exacto']:.4e}" if r.get("error_exacto") is not None else "-"
        print(f"{k:>4} | {xr:>14} | {fxr:>13} | {ea:>12} | {ep:>12} | {ee:>12}")


def imprimir_resultados_finales(
    resultado: dict,
    raiz_exacta_usuario: float | None = None,
) -> None:
    """Imprime el resumen final con raíz, iteraciones y todos los errores solicitados."""
    print("\n" + "=" * 68)
    print("RESULTADOS FINALES")
    print("=" * 68)

    estados_texto = {
        "convergido": "Convergió dentro de la tolerancia establecida",
        "raiz_exacta": "Se encontró la raíz exacta (f(x_r) = 0)",
        "max_iter": "Se alcanzó el máximo de iteraciones sin cumplir la tolerancia",
        "divergente": "El método divergió",
        "derivada_nula": "La derivada f'(x) se anuló y no se pudo continuar",
        "denominador_nulo": "División por cero en la fórmula de actualización",
        "sin_cambio_signo": "No se detectó cambio de signo en el dominio evaluado",
        "error_dominio": "Se salió del dominio real de definición de la función",
    }
    estado = resultado["estado"]
    print(f"Estado                          : {estados_texto.get(estado, estado)}")
    print(f"Número de iteraciones           : {resultado['iteraciones']}")

    xr = resultado.get("raiz")
    if xr is None:
        print("Raíz encontrada                 : No determinada")
        return

    fxr = resultado.get("f_raiz")
    print(f"Raíz encontrada (x_r)           : {xr:.10f}")
    if fxr is not None:
        print(f"Evaluación en la raíz f(x_r)    : {fxr:.6e}")
    if "g_raiz" in resultado and resultado["g_raiz"] is not None:
        print(f"Evaluación g(x_r)               : {resultado['g_raiz']:.10f}")

    err_abs = resultado.get("error_absoluto")
    err_pct = resultado.get("error_porcentual")
    print(
        f"Error absoluto (|x_k - x_{{k-1}}|): "
        f"{f'{err_abs:.6e}' if err_abs is not None else 'No aplica (1 sola iteración)'}"
    )
    print(
        f"Error porcentual aproximado     : "
        f"{f'{err_pct:.6e} %' if err_pct is not None else 'Indefinido / No aplica'}"
    )

    if "cota_intervalo" in resultado and resultado["cota_intervalo"] is not None:
        print(
            f"Cota geométrica (b - a) / 2     : {resultado['cota_intervalo']:.6e}"
        )

    raiz_ex = resultado.get("raiz_exacta")
    fuente_ex = resultado.get("fuente_raiz_exacta", "")
    if raiz_ex is not None:
        err_ex = resultado.get("error_exacto")
        err_ex_pct = resultado.get("error_exacto_pct")
        etiqueta_fuente = (
            "ingresada por el usuario" if raiz_exacta_usuario is not None else fuente_ex
        )
        print(f"\n--- Comparación con raíz exacta ({etiqueta_fuente}) ---")
        print(f"Raíz exacta de referencia       : {raiz_ex:.12f}")
        print(f"Error exacto (|x_exacta - x_r|) : {err_ex:.6e}")
        print(
            f"Error exacto porcentual         : "
            f"{f'{err_ex_pct:.6e} %' if err_ex_pct is not None else 'Indefinido (raíz exacta = 0)'}"
        )
    else:
        print("\nError exacto                    : No disponible (sin referencia exacta)")

    imprimir_resumen_iteraciones(resultado.get("historial", []))


def leer_funcion_interactiva(prompt: str = "Ingrese la función f(x) (ej: x^3 - x - 2): ") -> FuncionMatematica:
    """Solicita una función f(x) válida al usuario."""
    while True:
        entrada = input(prompt).strip()
        try:
            return parsear_funcion(entrada)
        except ValueError as err:
            print(f"Error: {err}")


def leer_numero_interactivo(
    prompt: str,
    defecto: float | None = None,
    permitir_vacio: bool = False,
) -> float | None:
    """Solicita un número o constante matemática al usuario."""
    while True:
        entrada = input(prompt).strip()
        if not entrada:
            if defecto is not None:
                return defecto
            if permitir_vacio:
                return None
            print("Error: debe ingresar un valor numérico.")
            continue
        try:
            return parsear_numero(entrada)
        except ValueError as err:
            print(f"Error: {err}")


def leer_parametros_iterativos(
    tol_defecto: float = TOL_DEFECTO,
    max_iter_defecto: int = MAX_ITER_DEFECTO,
) -> tuple[float, int]:
    """Solicita tolerancia y número máximo de iteraciones."""
    while True:
        tol_txt = input(f"Tolerancia (Enter para {tol_defecto:g}): ").strip()
        if not tol_txt:
            tol = tol_defecto
            break
        try:
            tol = parsear_numero(tol_txt)
            if tol <= 0:
                print("Error: la tolerancia debe ser mayor que 0.")
                continue
            break
        except ValueError as err:
            print(f"Error: {err}")

    while True:
        max_txt = input(f"Máximo de iteraciones (Enter para {max_iter_defecto}): ").strip()
        if not max_txt:
            max_iter = max_iter_defecto
            break
        try:
            max_iter = int(max_txt)
            if max_iter <= 0:
                print("Error: el máximo de iteraciones debe ser un entero positivo.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número entero positivo.")

    return tol, max_iter


def leer_raiz_exacta_opcional() -> float | None:
    """Permite al usuario ingresar opcionalmente la raíz exacta conocida."""
    return leer_numero_interactivo(
        "Raíz exacta conocida para comparar errores (Enter para calcular automáticamente): ",
        permitir_vacio=True,
    )


def leer_ruta_guardado_grafico(nombre_defecto: str) -> str | None:
    """Pregunta dónde guardar el gráfico generado."""
    resp = input(
        f"Archivo para guardar el gráfico (Enter para '{nombre_defecto}', 'n' para no guardar): "
    ).strip()
    if resp.lower() in {"n", "no"}:
        return None
    if not resp:
        return nombre_defecto
    if not os.path.splitext(resp)[1]:
        return f"{resp}.png"
    return resp


def _backend_es_interactivo() -> bool:
    """Indica si el backend actual de matplotlib puede mostrar ventanas GUI."""
    backend = matplotlib.get_backend().lower()
    return backend not in {"agg", "pdf", "ps", "svg", "cairo", "template"}


def enmascarar_saltos(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Inserta NaN donde hay saltos bruscos (asíntotas verticales) para evitar líneas falsas."""
    salida = ys.copy()
    finitos = salida[np.isfinite(salida)]
    if finitos.size < 4:
        return salida
    q1, q3 = np.percentile(finitos, [10, 90])
    escala = max(1.0, q3 - q1)
    diffs = np.abs(np.diff(salida))
    saltos = np.where(diffs > 15.0 * escala)[0]
    for idx in saltos:
        if np.isfinite(salida[idx]) and np.isfinite(salida[idx + 1]):
            salida[idx] = np.nan
    return salida


def calcular_rango_grafico(
    resultado: dict,
    intervalo_base: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Determina un rango [xmin, xmax] adecuado para visualizar función e iteraciones."""
    xs_interes: list[float] = []
    if intervalo_base is not None:
        xs_interes.extend([intervalo_base[0], intervalo_base[1]])
    for reg in resultado.get("historial", [])[:12]:
        for clave in ("xr", "a", "b", "x_anterior", "x_actual"):
            v = reg.get(clave)
            if v is not None and math.isfinite(v):
                xs_interes.append(v)
    if resultado.get("raiz") is not None and math.isfinite(resultado["raiz"]):
        xs_interes.append(resultado["raiz"])
    if resultado.get("raiz_exacta") is not None and math.isfinite(resultado["raiz_exacta"]):
        xs_interes.append(resultado["raiz_exacta"])

    if not xs_interes:
        return -5.0, 5.0

    xmin, xmax = min(xs_interes), max(xs_interes)
    span = xmax - xmin
    if span < 1e-6:
        centro = 0.5 * (xmin + xmax)
        margen = max(1.0, 0.25 * abs(centro))
        return centro - margen, centro + margen
    margen = 0.20 * span
    return xmin - margen, xmax + margen


def _graficar_convergencia(axes_conv: plt.Axes, resultado: dict) -> None:
    """Dibuja el panel de convergencia de las aproximaciones x_k."""
    historial = resultado.get("historial", [])
    iters = [r["iteracion"] for r in historial if r.get("xr") is not None]
    xrs = [r["xr"] for r in historial if r.get("xr") is not None]

    if iters:
        axes_conv.plot(iters, xrs, "o-", color="#1f77b4", linewidth=1.8, markersize=5, label="$x_k$ (aprox.)")
        if all("a" in r and "b" in r for r in historial):
            a_vals = [r["a"] for r in historial]
            b_vals = [r["b"] for r in historial]
            axes_conv.plot(iters, a_vals, "--", color="#2ca02c", alpha=0.7, linewidth=1.2, label="$a_k$")
            axes_conv.plot(iters, b_vals, "--", color="#ff7f0e", alpha=0.7, linewidth=1.2, label="$b_k$")
        if resultado.get("raiz_exacta") is not None:
            axes_conv.axhline(
                resultado["raiz_exacta"],
                color="#d62728",
                linestyle=":",
                linewidth=1.5,
                label=f"$x_{{exacta}}$ = {resultado['raiz_exacta']:.6g}",
            )
        elif resultado.get("raiz") is not None:
            axes_conv.axhline(
                resultado["raiz"],
                color="#d62728",
                linestyle=":",
                linewidth=1.5,
                label=f"$x_r$ = {resultado['raiz']:.6g}",
            )
        axes_conv.set_title("Convergencia de la aproximación $x_k$")
        axes_conv.set_xlabel("Iteración ($k$)")
        axes_conv.set_ylabel("Valor de $x$")
        axes_conv.grid(True, alpha=0.35)
        axes_conv.legend(loc="best", fontsize=8)
    else:
        axes_conv.text(0.5, 0.5, "Sin iteraciones registradas", ha="center", va="center", transform=axes_conv.transAxes)
        axes_conv.set_title("Convergencia de la aproximación")


def _graficar_errores(
    axes_err_abs: plt.Axes,
    axes_err_pct: plt.Axes,
    resultado: dict,
    tol: float | None = None,
) -> None:
    """Dibuja los paneles de error absoluto/exacto y error porcentual."""
    historial = resultado.get("historial", [])

    pares_ea = [(r["iteracion"], r["error_absoluto"]) for r in historial if r.get("error_absoluto") is not None and r["error_absoluto"] > 0]
    pares_ee = [(r["iteracion"], r["error_exacto"]) for r in historial if r.get("error_exacto") is not None and r["error_exacto"] > 0]
    pares_fx = [(r["iteracion"], abs(r["fxr"])) for r in historial if r.get("fxr") is not None and abs(r["fxr"]) > 0]

    tiene_datos_abs = False
    if pares_ea:
        axes_err_abs.semilogy(
            [p[0] for p in pares_ea],
            [p[1] for p in pares_ea],
            "o-",
            color="#1f77b4",
            linewidth=1.7,
            label="Error absoluto $|x_k - x_{k-1}|$",
        )
        tiene_datos_abs = True
    if pares_ee:
        axes_err_abs.semilogy(
            [p[0] for p in pares_ee],
            [p[1] for p in pares_ee],
            "s--",
            color="#d62728",
            linewidth=1.6,
            label="Error exacto $|x_{exacta} - x_k|$",
        )
        tiene_datos_abs = True
    if pares_fx:
        axes_err_abs.semilogy(
            [p[0] for p in pares_fx],
            [p[1] for p in pares_fx],
            "^:",
            color="#9467bd",
            linewidth=1.5,
            label="Residuo $|f(x_k)|$",
        )
        tiene_datos_abs = True
    if tol is not None and tol > 0 and tiene_datos_abs:
        axes_err_abs.axhline(tol, color="#2ca02c", linestyle="-.", linewidth=1.2, label=f"Tolerancia ({tol:g})")

    axes_err_abs.set_title("Evolución del error absoluto, exacto y $|f(x_k)|$")
    axes_err_abs.set_xlabel("Iteración ($k$)")
    axes_err_abs.set_ylabel("Magnitud (escala log)")
    axes_err_abs.grid(True, which="both", alpha=0.3)
    if tiene_datos_abs:
        axes_err_abs.legend(loc="best", fontsize=8)
    else:
        axes_err_abs.text(0.5, 0.5, "Error nulo (raíz exacta alcanzada)", ha="center", va="center", transform=axes_err_abs.transAxes)

    pares_ep = [(r["iteracion"], r["error_porcentual"]) for r in historial if r.get("error_porcentual") is not None and r["error_porcentual"] > 0]
    pares_eep = [(r["iteracion"], r["error_exacto_pct"]) for r in historial if r.get("error_exacto_pct") is not None and r["error_exacto_pct"] > 0]

    tiene_datos_pct = False
    if pares_ep:
        axes_err_pct.semilogy(
            [p[0] for p in pares_ep],
            [p[1] for p in pares_ep],
            "o-",
            color="#ff7f0e",
            linewidth=1.7,
            label=r"Error porcentual aprox. $\varepsilon_a$ (%)",
        )
        tiene_datos_pct = True
    if pares_eep:
        axes_err_pct.semilogy(
            [p[0] for p in pares_eep],
            [p[1] for p in pares_eep],
            "s--",
            color="#8c564b",
            linewidth=1.6,
            label=r"Error porcentual exacto $\varepsilon_t$ (%)",
        )
        tiene_datos_pct = True

    axes_err_pct.set_title("Evolución del error porcentual")
    axes_err_pct.set_xlabel("Iteración ($k$)")
    axes_err_pct.set_ylabel("Error (%) (escala log)")
    axes_err_pct.grid(True, which="both", alpha=0.3)
    if tiene_datos_pct:
        axes_err_pct.legend(loc="best", fontsize=8)
    else:
        axes_err_pct.text(0.5, 0.5, "Sin errores porcentuales positivos", ha="center", va="center", transform=axes_err_pct.transAxes)


def graficar_solucion_metodo(
    titulo_metodo: str,
    func: FuncionMatematica,
    resultado: dict,
    intervalo_base: tuple[float, float] | None = None,
    tol: float | None = None,
    dibujar_extra: Callable[[plt.Axes, plt.Axes, float, float], None] | None = None,
    guardar_ruta: str | None = None,
    mostrar: bool = True,
) -> plt.Figure:
    """Genera un tablero 2x2 con gráfica de f(x), geometría del método, convergencia y errores.

    `dibujar_extra(ax_func, ax_conv, xmin, xmax)` permite personalizar las construcciones
    geométricas propias de cada método (tangentes, secantes, cuerdas, telaraña, etc.).
    """
    xmin, xmax = calcular_rango_grafico(resultado, intervalo_base=intervalo_base)
    xs = np.linspace(xmin, xmax, 800)
    ys = enmascarar_saltos(xs, func.evaluar_vector(xs))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    ax_func, ax_conv = axes[0, 0], axes[0, 1]
    ax_err_abs, ax_err_pct = axes[1, 0], axes[1, 1]

    ax_func.axhline(0.0, color="#444444", linewidth=1.0)
    ax_func.axvline(0.0, color="#aaaaaa", linewidth=0.8, linestyle="--")
    ax_func.plot(xs, ys, color="#1f77b4", linewidth=2.2, label=f"$f(x) = {func.como_latex()}$")

    if dibujar_extra is not None:
        dibujar_extra(ax_func, ax_conv, xmin, xmax)

    historial = resultado.get("historial", [])
    for reg in historial[:3]:
        xr_k = reg.get("xr")
        fxr_k = reg.get("fxr")
        if xr_k is not None and fxr_k is not None and math.isfinite(xr_k) and math.isfinite(fxr_k):
            ax_func.scatter([xr_k], [fxr_k], color="#ff7f0e", zorder=5, s=42)
            ax_func.annotate(
                f"$x_{{{reg['iteracion']}}}$",
                (xr_k, fxr_k),
                textcoords="offset points",
                xytext=(5, 7),
                fontsize=8,
                color="#b34700",
            )

    raiz = resultado.get("raiz")
    f_raiz = resultado.get("f_raiz")
    if raiz is not None and math.isfinite(raiz):
        y_mark = f_raiz if (f_raiz is not None and math.isfinite(f_raiz)) else 0.0
        ax_func.axvline(raiz, color="#d62728", linestyle="--", linewidth=1.3, alpha=0.8)
        ax_func.scatter(
            [raiz],
            [y_mark],
            color="#d62728",
            marker="*",
            s=170,
            zorder=7,
            label=f"Raíz $x_r \\approx {raiz:.6f}$",
        )

    ax_func.set_title(f"Función $f(x)$ y solución ({titulo_metodo})")
    ax_func.set_xlabel("$x$")
    ax_func.set_ylabel("$f(x)$")
    ax_func.grid(True, alpha=0.35)
    ax_func.legend(loc="best", fontsize=8)

    if not ax_conv.lines and not ax_conv.collections:
        _graficar_convergencia(ax_conv, resultado)
    _graficar_errores(ax_err_abs, ax_err_pct, resultado, tol=tol)

    raiz_txt = f"{raiz:.8f}" if raiz is not None else "No determinada"
    fig.suptitle(
        f"{titulo_metodo} | $f(x) = {func.como_latex()}$ | "
        f"Raíz: {raiz_txt} | Iteraciones: {resultado.get('iteraciones', 0)}",
        fontsize=12,
        fontweight="bold",
    )

    if guardar_ruta:
        fig.savefig(guardar_ruta, dpi=150, bbox_inches="tight")
        print(f"\nGráfico guardado en: {os.path.abspath(guardar_ruta)}")

    if mostrar and _backend_es_interactivo():
        plt.show()

    return fig
