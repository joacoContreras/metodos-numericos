"""Método numérico de Bisección para localización de raíces.

A partir de una función f(x) continua o de una tabla de puntos (x, y) con
interpolación lineal por tramos en un intervalo [a, b] con cambio de signo
f(a)*f(b) < 0:
- Permite alternar con banderas entre entrada definida en código o por consola
  (`USAR_ENTRADA_EN_CODIGO`), y entre función analítica o tabla de datos
  (`USAR_TABLA`)
- Muestra paso a paso las 3 primeras iteraciones (evaluaciones, cambio de signo,
  nuevo subintervalo, raíz aproximada y errores)
- Informa la raíz encontrada, el número de iteraciones, el error absoluto, el
  error porcentual y el error exacto (contra referencia del usuario o cálculo de
  alta precisión)
- Genera un gráfico 2x2 con f(x) y los intervalos, la convergencia de x_k y la
  evolución de los errores
"""

from __future__ import annotations

import bisect
import math
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np

from localizacion_raices_comun import (
    MAX_ITER_DEFECTO,
    TOL_CERO,
    TOL_DEFECTO,
    FuncionMatematica,
    calcular_error_absoluto,
    calcular_error_exacto,
    calcular_error_porcentual,
    calcular_raiz_exacta_referencia,
    completar_errores_exactos,
    graficar_solucion_metodo,
    imprimir_resultados_finales,
    leer_funcion_interactiva,
    leer_numero_interactivo,
    leer_parametros_iterativos,
    leer_raiz_exacta_opcional,
    leer_ruta_guardado_grafico,
    normalizar_cero,
    parsear_funcion,
    parsear_numero,
)

# --- BANDERAS Y ENTRADA DESDE EL CÓDIGO (opcional) ---
# True: usa función/tabla, intervalo, tolerancia, etc. definidos aquí en el código.
# False: solicita todos los datos de forma interactiva por consola.
USAR_ENTRADA_EN_CODIGO: bool = True

# True: utiliza datos de una tabla (x, y) con interpolación lineal por tramos.
# False: utiliza una función matemática f(x).
USAR_TABLA: bool = False

# Opción 1 (USAR_TABLA = False): texto (ej. "x^3 - x - 2"), FuncionMatematica o callable Python.
FUNCION_EN_CODIGO: str | FuncionMatematica | Callable[[float], float] | None = "30.95 * x^3 - 74.22* x^2 + 58.60 * x - 15.33"

# Opción 2 (USAR_TABLA = True): tabla de puntos (x, y).
TABLA_EN_CODIGO: list[tuple[float | str, float | str]] = [
    (0.5, -0.716),
    (0.8, -0.103),
    (1.3, 3.419),
    (2.0, 52.598)
]

# Parámetros para ejecución desde el código:
# En modo tabla, A_EN_CODIGO y B_EN_CODIGO pueden dejarse en None para tomar
# automáticamente el primer subintervalo de la tabla con cambio de signo.
A_EN_CODIGO: float | str | None = 0.5
B_EN_CODIGO: float | str | None = 2.0
TOL_EN_CODIGO: float | str = TOL_DEFECTO
MAX_ITER_EN_CODIGO: int = MAX_ITER_DEFECTO
RAIZ_EXACTA_EN_CODIGO: float | str | None = None
PASOS_VISIBLES_EN_CODIGO: int = 3
MOSTRAR_PASOS_EN_CODIGO: bool = True
GUARDAR_GRAFICO_EN_CODIGO: str | None = "grafico_biseccion.png"
MOSTRAR_GRAFICO_EN_CODIGO: bool = True


def _convertir_numero(valor: float | int | str, nombre: str) -> float:
    """Convierte un valor numérico (número o texto matemático) a float finito."""
    if isinstance(valor, str):
        return parsear_numero(valor)
    if isinstance(valor, bool):
        raise ValueError(f"{nombre} debe ser un número real finito.")
    try:
        real = float(valor)
    except (TypeError, ValueError, OverflowError) as err:
        raise ValueError(f"{nombre} debe ser un número real finito.") from err
    if not math.isfinite(real):
        raise ValueError(f"{nombre} debe ser un número real finito.")
    return normalizar_cero(real)


class FuncionPython:
    """Adapta una función Python f(x) a la interfaz de localización de raíces."""

    def __init__(self, fn: Callable[[float], float], descripcion: str | None = None) -> None:
        self._fn = fn
        nombre = getattr(fn, "__name__", "")
        if descripcion:
            self.descripcion = descripcion
        elif nombre and nombre != "<lambda>":
            self.descripcion = f"{nombre}(x)"
        else:
            self.descripcion = "función Python f(x)"
        self.expr = None

    def __call__(self, x_val: float) -> float:
        return self.evaluar(x_val)

    def evaluar(self, x_val: float) -> float:
        try:
            res = self._fn(float(x_val))
            if isinstance(res, complex):
                if abs(res.imag) > 1e-12:
                    raise ValueError(f"f({x_val:g}) produce un valor complejo ({res}).")
                val = float(res.real)
            else:
                val = float(res)
        except ValueError:
            raise
        except Exception as err:
            raise ValueError(f"No se pudo evaluar la función en x = {x_val:g}: {err}") from err
        if not math.isfinite(val):
            raise ValueError(f"La función no es finita en x = {x_val:g}.")
        return normalizar_cero(val)

    def evaluar_vector(self, xs: np.ndarray) -> np.ndarray:
        ys = np.full(xs.shape, np.nan, dtype=float)
        for idx, xv in enumerate(xs):
            try:
                ys[idx] = self.evaluar(float(xv))
            except ValueError:
                ys[idx] = np.nan
        return ys

    def como_texto(self) -> str:
        return self.descripcion

    def como_latex(self) -> str:
        return r"\mathrm{f(x)\ en\ Python}"


class FuncionTablaLineal:
    """Representa una función definida por una tabla (x, y) mediante interpolación lineal por tramos."""

    def __init__(self, puntos: Sequence[tuple[float | str, float | str]]) -> None:
        if len(puntos) < 2:
            raise ValueError("La tabla debe contener al menos 2 puntos (x, y).")

        pares: list[tuple[float, float]] = []
        for idx, par in enumerate(puntos):
            if len(par) != 2:
                raise ValueError(f"El punto {idx} de la tabla debe tener exactamente 2 valores (x, y).")
            x_val = _convertir_numero(par[0], f"x[{idx}]")
            y_val = _convertir_numero(par[1], f"y[{idx}]")
            pares.append((x_val, y_val))

        pares.sort(key=lambda item: item[0])
        xs = [p[0] for p in pares]
        for i in range(len(xs) - 1):
            if xs[i] == xs[i + 1]:
                raise ValueError(f"La abscisa x = {xs[i]:g} está repetida en la tabla.")

        self.puntos = pares
        self.xs = xs
        self.ys = [p[1] for p in pares]
        self.x_min = self.xs[0]
        self.x_max = self.xs[-1]
        self.expr = None

    def __call__(self, x_val: float) -> float:
        return self.evaluar(x_val)

    def evaluar(self, x_val: float) -> float:
        if not math.isfinite(x_val):
            raise ValueError("El valor de x debe ser finito.")
        tol_borde = 1e-12 * max(1.0, abs(self.x_min), abs(self.x_max))
        if x_val < self.x_min - tol_borde or x_val > self.x_max + tol_borde:
            raise ValueError(
                f"El valor x = {x_val:g} está fuera del rango de la tabla [{self.x_min:g}, {self.x_max:g}]."
            )

        x_clamped = min(max(float(x_val), self.x_min), self.x_max)
        idx = bisect.bisect_right(self.xs, x_clamped) - 1
        idx = max(0, min(idx, len(self.xs) - 2))

        x0, y0 = self.xs[idx], self.ys[idx]
        x1, y1 = self.xs[idx + 1], self.ys[idx + 1]
        if x_clamped == x0:
            return normalizar_cero(y0)
        if x_clamped == x1:
            return normalizar_cero(y1)

        t = (x_clamped - x0) / (x1 - x0)
        return normalizar_cero(y0 + t * (y1 - y0))

    def evaluar_vector(self, xs: np.ndarray) -> np.ndarray:
        arr = np.asarray(xs, dtype=float)
        ys = np.interp(arr, self.xs, self.ys, left=np.nan, right=np.nan)
        return np.where(np.abs(ys) < 1e-15, 0.0, ys)

    def detectar_intervalos_cambio_signo(self) -> list[tuple[float, float]]:
        """Retorna los subintervalos consecutivos [x_i, x_{i+1}] con raíz o cambio de signo."""
        intervalos: list[tuple[float, float]] = []
        for i in range(len(self.puntos) - 1):
            x0, y0 = self.puntos[i]
            x1, y1 = self.puntos[i + 1]
            if abs(y0) <= TOL_CERO or abs(y1) <= TOL_CERO or y0 * y1 < 0.0:
                intervalos.append((x0, x1))
        return intervalos

    def como_texto(self) -> str:
        return (
            f"Interpolación lineal por tramos "
            f"(tabla de {len(self.puntos)} puntos en [{self.x_min:g}, {self.x_max:g}])"
        )

    def como_latex(self) -> str:
        return rf"\mathrm{{Tabla\ lineal\ ({len(self.puntos)}\ puntos)}}"


def imprimir_tabla_datos(func: FuncionTablaLineal) -> None:
    """Muestra la tabla de puntos (x, y) cargada."""
    print("\n--- Tabla de datos (x, y) ---")
    print(f"{'i':>3} | {'x_i':>14} | {'y_i = f(x_i)':>16}")
    print("-" * 40)
    for i, (xv, yv) in enumerate(func.puntos):
        print(f"{i:>3} | {xv:>14.8g} | {yv:>16.8g}")


def leer_tabla_interactiva() -> FuncionTablaLineal:
    """Solicita por consola una tabla de puntos (x, y) válida."""
    while True:
        cant_txt = input("Cantidad de puntos de la tabla (>= 2): ").strip()
        try:
            n = int(cant_txt)
            if n < 2:
                print("Error: la tabla debe tener al menos 2 puntos.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número entero mayor o igual a 2.")

    print("Ingrese cada punto como 'x y' o 'x; y' (ejemplo: 1.5 -0.125 o 3/2; -1/8):")
    while True:
        puntos: list[tuple[float, float]] = []
        for i in range(n):
            while True:
                entrada = input(f"  Punto {i}: ").strip()
                partes = entrada.split(";") if ";" in entrada else entrada.split()
                if len(partes) != 2:
                    print("Error: ingrese exactamente dos valores (x e y).")
                    continue
                try:
                    xv = parsear_numero(partes[0])
                    yv = parsear_numero(partes[1])
                    puntos.append((xv, yv))
                    break
                except ValueError as err:
                    print(f"Error: {err}")
        try:
            return FuncionTablaLineal(puntos)
        except ValueError as err:
            print(f"Error en la tabla: {err} Vuelva a ingresar los puntos.")


def biseccion(
    func: FuncionMatematica | FuncionTablaLineal | FuncionPython,
    a: float,
    b: float,
    tol: float = TOL_DEFECTO,
    max_iter: int = MAX_ITER_DEFECTO,
    raiz_exacta: float | None = None,
    pasos_visibles: int = 3,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta el método de Bisección en [a, b] hasta cumplir tol o max_iter."""
    if tol <= 0 or not math.isfinite(tol):
        raise ValueError("La tolerancia debe ser un número positivo finito.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("El máximo de iteraciones debe ser un entero positivo.")
    if a == b:
        raise ValueError("Los extremos del intervalo [a, b] deben ser distintos.")
    if a > b:
        a, b = b, a
        if mostrar_pasos:
            print(f"\nAviso: se ordenó el intervalo a [{a:g}, {b:g}].")

    fa = func.evaluar(a)
    fb = func.evaluar(b)
    a0, b0 = a, b

    if abs(fa) <= TOL_CERO:
        res = {
            "estado": "raiz_exacta",
            "raiz": a,
            "f_raiz": fa,
            "iteraciones": 0,
            "error_absoluto": 0.0,
            "error_porcentual": 0.0,
            "cota_intervalo": 0.0,
            "intervalo_inicial": (a0, b0),
            "historial": [],
        }
        completar_errores_exactos(func, res, raiz_exacta_usuario=a if raiz_exacta is None else raiz_exacta, intervalo=(a0, b0))
        return res

    if abs(fb) <= TOL_CERO:
        res = {
            "estado": "raiz_exacta",
            "raiz": b,
            "f_raiz": fb,
            "iteraciones": 0,
            "error_absoluto": 0.0,
            "error_porcentual": 0.0,
            "cota_intervalo": 0.0,
            "intervalo_inicial": (a0, b0),
            "historial": [],
        }
        completar_errores_exactos(func, res, raiz_exacta_usuario=b if raiz_exacta is None else raiz_exacta, intervalo=(a0, b0))
        return res

    if fa * fb > 0.0:
        raise ValueError(
            f"No hay cambio de signo en [{a:g}, {b:g}]: "
            f"f({a:g}) = {fa:.6g} y f({b:g}) = {fb:.6g} tienen el mismo signo."
        )

    raiz_ref_previa = raiz_exacta
    if raiz_ref_previa is None:
        raiz_ref_previa, _ = calcular_raiz_exacta_referencia(func, 0.5 * (a + b), intervalo=(a0, b0))

    if mostrar_pasos:
        if isinstance(func, FuncionTablaLineal):
            imprimir_tabla_datos(func)
        print(f"\nFunción: f(x) = {func.como_texto()}")
        print(f"Intervalo inicial: [{a0:g}, {b0:g}] | f(a) = {fa:.6f} | f(b) = {fb:.6f}")
        print(f"Tolerancia: {tol:.2e} | Máximo de iteraciones: {max_iter}")
        print(f"\n=== PRIMERAS {min(pasos_visibles, max_iter)} ITERACIONES (PASO A PASO) ===")

    historial: list[dict] = []
    xr_anterior: float | None = None
    estado = "max_iter"

    for k in range(1, max_iter + 1):
        xr = 0.5 * (a + b)
        fxr = func.evaluar(xr)
        err_abs = calcular_error_absoluto(xr, xr_anterior)
        err_pct = calcular_error_porcentual(xr, xr_anterior)
        cota_mitad = 0.5 * (b - a)
        err_ex_k, err_ex_pct_k = calcular_error_exacto(xr, raiz_ref_previa)

        producto = fa * fxr
        if abs(fxr) <= TOL_CERO:
            decision = "f(x_r) = 0 -> se encontró la raíz exacta"
            a_sig, b_sig = xr, xr
        elif producto < 0.0:
            decision = f"f(a)*f(x_r) = {producto:.4e} < 0 -> la raíz está en [a, x_r] = [{a:.6f}, {xr:.6f}]"
            a_sig, b_sig = a, xr
        else:
            decision = f"f(a)*f(x_r) = {producto:.4e} > 0 -> la raíz está en [x_r, b] = [{xr:.6f}, {b:.6f}]"
            a_sig, b_sig = xr, b

        historial.append(
            {
                "iteracion": k,
                "a": a,
                "b": b,
                "fa": fa,
                "fb": fb,
                "xr": xr,
                "fxr": fxr,
                "error_absoluto": err_abs,
                "error_porcentual": err_pct,
                "cota_intervalo": cota_mitad,
                "error_exacto": err_ex_k,
                "error_exacto_pct": err_ex_pct_k,
            }
        )

        if mostrar_pasos and k <= pasos_visibles:
            print(f"\n--- Iteración {k} ---")
            print(f"  Intervalo actual : [{a:.8f}, {b:.8f}]")
            print(f"  Evaluación extremos: f(a) = {fa:.8f} | f(b) = {fb:.8f}")
            print(f"  Punto medio      : x_r = ({a:.8f} + {b:.8f}) / 2 = {xr:.8f}")
            print(f"  Evaluación f(x_r): f({xr:.8f}) = {fxr:.8e}")
            print(f"  Decisión         : {decision}")
            ea_txt = f"{err_abs:.6e}" if err_abs is not None else f"N/A en iter. 1 (cota = {cota_mitad:.6e})"
            ep_txt = f"{err_pct:.6e} %" if err_pct is not None else "N/A en iter. 1"
            ee_txt = f"{err_ex_k:.6e}" if err_ex_k is not None else "N/D"
            print(f"  Error absoluto   : {ea_txt}")
            print(f"  Error porcentual : {ep_txt}")
            print(f"  Error exacto     : {ee_txt}")

        if abs(fxr) <= TOL_CERO:
            estado = "raiz_exacta"
            break
        if err_abs is not None and err_abs <= tol:
            estado = "convergido"
            break

        if producto < 0.0:
            b = b_sig
            fb = fxr
        else:
            a = a_sig
            fa = fxr
        xr_anterior = xr

        if mostrar_pasos and k == pasos_visibles and k < max_iter:
            print(
                f"\n... (se mostraron las {pasos_visibles} primeras iteraciones; "
                "continuando hasta convergencia o máximo de iteraciones) ..."
            )

    ultimo = historial[-1]
    resultado = {
        "estado": estado,
        "raiz": ultimo["xr"],
        "f_raiz": ultimo["fxr"],
        "iteraciones": len(historial),
        "error_absoluto": ultimo["error_absoluto"],
        "error_porcentual": ultimo["error_porcentual"],
        "cota_intervalo": ultimo["cota_intervalo"],
        "intervalo_inicial": (a0, b0),
        "historial": historial,
    }
    completar_errores_exactos(
        func,
        resultado,
        raiz_exacta_usuario=raiz_exacta,
        intervalo=(a0, b0),
    )
    return resultado


def graficar_biseccion(
    func: FuncionMatematica | FuncionTablaLineal | FuncionPython,
    resultado: dict,
    tol: float = TOL_DEFECTO,
    guardar_ruta: str | None = "grafico_biseccion.png",
    mostrar: bool = True,
) -> plt.Figure:
    """Genera el gráfico multipanel del método de Bisección."""
    a0, b0 = resultado["intervalo_inicial"]
    historial = resultado.get("historial", [])

    def _dibujar_intervalos(ax_func: plt.Axes, _ax_conv: plt.Axes, _xmin: float, _xmax: float) -> None:
        ax_func.axvspan(a0, b0, color="#1f77b4", alpha=0.07, label=f"Intervalo inicial $[{a0:g}, {b0:g}]$")
        if isinstance(func, FuncionTablaLineal):
            ax_func.scatter(
                func.xs,
                func.ys,
                color="#1f77b4",
                s=42,
                zorder=4,
                label="Datos de la tabla",
            )
        colores = ["#2ca02c", "#9467bd", "#8c564b"]
        for idx, reg in enumerate(historial[:3]):
            c = colores[idx % len(colores)]
            ax_func.axvline(reg["a"], color=c, linestyle=":", alpha=0.55, linewidth=1.0)
            ax_func.axvline(reg["b"], color=c, linestyle=":", alpha=0.55, linewidth=1.0)
            ax_func.plot(
                [reg["xr"], reg["xr"]],
                [0.0, reg["fxr"]],
                linestyle="--",
                color="#ff7f0e",
                alpha=0.7,
                linewidth=1.1,
            )

    return graficar_solucion_metodo(
        titulo_metodo="Método de Bisección",
        func=func,
        resultado=resultado,
        intervalo_base=(a0, b0),
        tol=tol,
        dibujar_extra=_dibujar_intervalos,
        guardar_ruta=guardar_ruta,
        mostrar=mostrar,
    )


def _resolver_funcion_en_codigo() -> FuncionMatematica | FuncionTablaLineal | FuncionPython:
    """Construye la función o tabla definida en código según USAR_TABLA."""
    if USAR_TABLA:
        return FuncionTablaLineal(TABLA_EN_CODIGO)
    if FUNCION_EN_CODIGO is None:
        raise ValueError("Defina FUNCION_EN_CODIGO cuando USAR_TABLA = False.")
    if isinstance(FUNCION_EN_CODIGO, FuncionMatematica):
        return FUNCION_EN_CODIGO
    if isinstance(FUNCION_EN_CODIGO, str):
        return parsear_funcion(FUNCION_EN_CODIGO)
    if callable(FUNCION_EN_CODIGO):
        return FuncionPython(FUNCION_EN_CODIGO)
    raise ValueError("FUNCION_EN_CODIGO debe ser un texto, FuncionMatematica o función Python.")


def _resolver_intervalo_en_codigo(
    func: FuncionMatematica | FuncionTablaLineal | FuncionPython,
) -> tuple[float, float]:
    """Obtiene [a, b] desde las constantes en código (o detecta en tabla si se deja None)."""
    if A_EN_CODIGO is None and B_EN_CODIGO is None:
        if isinstance(func, FuncionTablaLineal):
            intervalos = func.detectar_intervalos_cambio_signo()
            if not intervalos:
                raise ValueError(
                    "No se detectó cambio de signo ni raíz en TABLA_EN_CODIGO; "
                    "defina A_EN_CODIGO y B_EN_CODIGO o revise los datos."
                )
            return intervalos[0]
        raise ValueError("Debe definir A_EN_CODIGO y B_EN_CODIGO cuando usa una función.")
    if A_EN_CODIGO is None or B_EN_CODIGO is None:
        raise ValueError("Debe definir tanto A_EN_CODIGO como B_EN_CODIGO.")
    return _convertir_numero(A_EN_CODIGO, "A_EN_CODIGO"), _convertir_numero(B_EN_CODIGO, "B_EN_CODIGO")


def ejecutar_desde_codigo() -> dict | None:
    """Ejecuta el método de Bisección usando los datos y banderas definidos en el código."""
    origen = "TABLA (INTERPOLACIÓN LINEAL)" if USAR_TABLA else "FUNCIÓN EN CÓDIGO"
    print(f"=== MÉTODO NUMÉRICO: BISECCIÓN ({origen}) ===")
    try:
        func = _resolver_funcion_en_codigo()
        a, b = _resolver_intervalo_en_codigo(func)
        tol = _convertir_numero(TOL_EN_CODIGO, "TOL_EN_CODIGO")
        max_iter = MAX_ITER_EN_CODIGO
        raiz_ex = (
            None
            if RAIZ_EXACTA_EN_CODIGO is None
            else _convertir_numero(RAIZ_EXACTA_EN_CODIGO, "RAIZ_EXACTA_EN_CODIGO")
        )
        resultado = biseccion(
            func,
            a=a,
            b=b,
            tol=tol,
            max_iter=max_iter,
            raiz_exacta=raiz_ex,
            pasos_visibles=PASOS_VISIBLES_EN_CODIGO,
            mostrar_pasos=MOSTRAR_PASOS_EN_CODIGO,
        )
    except (ValueError, ArithmeticError) as err:
        print(f"\nError al ejecutar Bisección: {err}")
        return None

    imprimir_resultados_finales(resultado, raiz_exacta_usuario=raiz_ex)
    if GUARDAR_GRAFICO_EN_CODIGO is not None or MOSTRAR_GRAFICO_EN_CODIGO:
        graficar_biseccion(
            func,
            resultado,
            tol=tol,
            guardar_ruta=GUARDAR_GRAFICO_EN_CODIGO,
            mostrar=MOSTRAR_GRAFICO_EN_CODIGO,
        )
    return resultado


def ejecutar_desde_consola() -> None:
    """Punto de entrada interactivo por consola para el método de Bisección."""
    origen = "TABLA DE DATOS" if USAR_TABLA else "FUNCIÓN"
    print(f"=== MÉTODO NUMÉRICO: BISECCIÓN (ENTRADA POR CONSOLA - {origen}) ===")

    if USAR_TABLA:
        func: FuncionMatematica | FuncionTablaLineal | FuncionPython = leer_tabla_interactiva()
        imprimir_tabla_datos(func)
        intervalos = func.detectar_intervalos_cambio_signo()
        a_def: float | None = None
        b_def: float | None = None
        if intervalos:
            a_def, b_def = intervalos[0]
            sugerencias = ", ".join(f"[{lo:g}, {hi:g}]" for lo, hi in intervalos)
            print(f"\nSubintervalos con cambio de signo o raíz detectados: {sugerencias}")
        prompt_a = f"Extremo inferior a (Enter para {a_def:g}): " if a_def is not None else "Extremo inferior a: "
        prompt_b = f"Extremo superior b (Enter para {b_def:g}): " if b_def is not None else "Extremo superior b: "
        a = leer_numero_interactivo(prompt_a, defecto=a_def)
        b = leer_numero_interactivo(prompt_b, defecto=b_def)
    else:
        func = leer_funcion_interactiva()
        a = leer_numero_interactivo("Extremo inferior a: ")
        b = leer_numero_interactivo("Extremo superior b: ")

    assert a is not None and b is not None
    tol, max_iter = leer_parametros_iterativos()
    raiz_ex = leer_raiz_exacta_opcional()

    try:
        resultado = biseccion(
            func,
            a=a,
            b=b,
            tol=tol,
            max_iter=max_iter,
            raiz_exacta=raiz_ex,
            pasos_visibles=3,
            mostrar_pasos=True,
        )
    except ValueError as err:
        print(f"\nError al ejecutar Bisección: {err}")
        return

    imprimir_resultados_finales(resultado, raiz_exacta_usuario=raiz_ex)
    ruta = leer_ruta_guardado_grafico("grafico_biseccion.png")
    graficar_biseccion(func, resultado, tol=tol, guardar_ruta=ruta, mostrar=True)


def main() -> None:
    """Selecciona el origen de entrada según USAR_ENTRADA_EN_CODIGO."""
    if USAR_ENTRADA_EN_CODIGO:
        ejecutar_desde_codigo()
        return
    ejecutar_desde_consola()


if __name__ == "__main__":
    main()
