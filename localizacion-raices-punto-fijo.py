"""Método numérico de Punto Fijo para localización de raíces.

Reescribe f(x) = 0 como x = g(x) e itera x_k = g(x_{k-1}) a partir de x_0:
- Verifica automáticamente el criterio local de convergencia |g'(x_0)| < 1
- Muestra paso a paso las 3 primeras iteraciones
- Informa raíz encontrada, número de iteraciones, error absoluto, error porcentual
  y error exacto
- Genera un gráfico 2x2 con f(x), diagrama de telaraña (y = g(x) frente a y = x)
  y evolución de los errores
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from localizacion_raices_comun import (
    MAX_ITER_DEFECTO,
    TOL_CERO,
    TOL_DEFECTO,
    UMBRAL_DIVERGENCIA,
    FuncionMatematica,
    calcular_error_absoluto,
    calcular_error_exacto,
    calcular_error_porcentual,
    completar_errores_exactos,
    enmascarar_saltos,
    graficar_solucion_metodo,
    imprimir_resultados_finales,
    leer_numero_interactivo,
    leer_parametros_iterativos,
    leer_raiz_exacta_opcional,
    leer_ruta_guardado_grafico,
    parsear_funcion,
)


def punto_fijo(
    g_func: FuncionMatematica,
    x0: float,
    f_func: FuncionMatematica | None = None,
    tol: float = TOL_DEFECTO,
    max_iter: int = MAX_ITER_DEFECTO,
    raiz_exacta: float | None = None,
    pasos_visibles: int = 3,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta el método de Punto Fijo x_k = g(x_{k-1}) desde x_0."""
    if f_func is None:
        x_sym = sp.Symbol("x", real=True)
        f_func = FuncionMatematica(f"({g_func.como_texto()}) - x", sp.simplify(g_func.expr - x_sym))

    try:
        dg_func: FuncionMatematica | None = g_func.derivar()
    except Exception:
        dg_func = None

    dg_x0: float | None = None
    if dg_func is not None:
        try:
            dg_x0 = dg_func.evaluar(x0)
        except ValueError:
            dg_x0 = None

    if mostrar_pasos:
        print(f"\nFunción objetivo : f(x) = {f_func.como_texto()}")
        print(f"Función iteración: g(x) = {g_func.como_texto()}")
        if dg_func is not None:
            print(f"Derivada g'(x)   : {dg_func.como_texto()}")
        print(f"Valor inicial x_0 = {x0:g} | Tolerancia: {tol:.2e} | Máx. iteraciones: {max_iter}")
        if dg_x0 is not None:
            estado_conv = "|g'(x_0)| < 1 (convergencia local favorable)" if abs(dg_x0) < 1.0 else "|g'(x_0)| >= 1 (puede diverger)"
            print(f"Criterio local   : |g'({x0:g})| = {abs(dg_x0):.6f} -> {estado_conv}")
        print(f"\n=== PRIMERAS {min(pasos_visibles, max_iter)} ITERACIONES (PASO A PASO) ===")

    historial: list[dict] = []
    x_actual = float(x0)
    estado = "max_iter"

    for k in range(1, max_iter + 1):
        try:
            x_nuevo = g_func.evaluar(x_actual)
        except ValueError as err:
            estado = "error_dominio"
            if mostrar_pasos:
                print(f"\nError en iteración {k}: {err}")
            break

        if not math.isfinite(x_nuevo) or abs(x_nuevo) > UMBRAL_DIVERGENCIA:
            estado = "divergente"
            if mostrar_pasos:
                print(f"\nDivergencia detectada en la iteración {k} (x_{k} = {x_nuevo}).")
            break

        try:
            fx_nuevo = f_func.evaluar(x_nuevo)
        except ValueError:
            fx_nuevo = float("nan")

        dg_prev: float | None = None
        if dg_func is not None:
            try:
                dg_prev = dg_func.evaluar(x_actual)
            except ValueError:
                dg_prev = None

        err_abs = calcular_error_absoluto(x_nuevo, x_actual)
        err_pct = calcular_error_porcentual(x_nuevo, x_actual)
        err_ex_k, err_ex_pct_k = calcular_error_exacto(x_nuevo, raiz_exacta)

        historial.append(
            {
                "iteracion": k,
                "x_anterior": x_actual,
                "xr": x_nuevo,
                "fxr": fx_nuevo if math.isfinite(fx_nuevo) else None,
                "dg_prev": dg_prev,
                "error_absoluto": err_abs,
                "error_porcentual": err_pct,
                "error_exacto": err_ex_k,
                "error_exacto_pct": err_ex_pct_k,
            }
        )

        if mostrar_pasos and k <= pasos_visibles:
            print(f"\n--- Iteración {k} ---")
            print(f"  x_{{{k - 1}}}           = {x_actual:.8f}")
            print(f"  x_{{{k}}} = g(x_{{{k - 1}}}) = {x_nuevo:.8f}")
            if math.isfinite(fx_nuevo):
                print(f"  f(x_{{{k}}})        = {fx_nuevo:.8e}")
            if dg_prev is not None:
                print(f"  |g'(x_{{{k - 1}}})|     = {abs(dg_prev):.6f}")
            print(f"  Error absoluto   : {err_abs:.6e}")
            ep_txt = f"{err_pct:.6e} %" if err_pct is not None else "Indefinido (x_k = 0)"
            ee_txt = f"{err_ex_k:.6e}" if err_ex_k is not None else "Se calculará al finalizar"
            print(f"  Error porcentual : {ep_txt}")
            print(f"  Error exacto     : {ee_txt}")

        x_actual = x_nuevo

        if math.isfinite(fx_nuevo) and abs(fx_nuevo) <= TOL_CERO and (err_abs is not None and err_abs <= TOL_CERO):
            estado = "raiz_exacta"
            break
        if err_abs is not None and err_abs <= tol:
            estado = "convergido"
            break

        if mostrar_pasos and k == pasos_visibles and k < max_iter:
            print(
                "\n... (se mostraron las 3 primeras iteraciones; "
                "continuando hasta convergencia o máximo de iteraciones) ..."
            )

    if estado in {"divergente", "error_dominio"} or not historial:
        raiz_fin = None
        f_raiz_fin = None
        g_raiz_fin = None
        ea_fin = None
        ep_fin = None
    else:
        ultimo = historial[-1]
        raiz_fin = ultimo["xr"]
        f_raiz_fin = ultimo["fxr"]
        g_raiz_fin = ultimo["xr"]
        ea_fin = ultimo["error_absoluto"]
        ep_fin = ultimo["error_porcentual"]

    resultado = {
        "estado": estado,
        "raiz": raiz_fin,
        "f_raiz": f_raiz_fin,
        "g_raiz": g_raiz_fin,
        "x0": x0,
        "f_func": f_func,
        "g_func": g_func,
        "iteraciones": len(historial),
        "error_absoluto": ea_fin,
        "error_porcentual": ep_fin,
        "historial": historial,
    }
    completar_errores_exactos(func=f_func, resultado=resultado, raiz_exacta_usuario=raiz_exacta)
    return resultado


def graficar_punto_fijo(
    resultado: dict,
    tol: float = TOL_DEFECTO,
    guardar_ruta: str | None = "grafico_punto_fijo.png",
    mostrar: bool = True,
) -> plt.Figure:
    """Genera el gráfico 2x2 de Punto Fijo (f(x), diagrama telaraña y errores)."""
    f_func: FuncionMatematica = resultado["f_func"]
    g_func: FuncionMatematica = resultado["g_func"]
    x0: float = resultado["x0"]
    historial = resultado.get("historial", [])

    def _dibujar_telarana(ax_func: plt.Axes, ax_conv: plt.Axes, xmin: float, xmax: float) -> None:
        ax_func.axvline(x0, color="#2ca02c", linestyle=":", linewidth=1.2, label=f"$x_0 = {x0:g}$")

        xs = np.linspace(xmin, xmax, 600)
        ys_g = enmascarar_saltos(xs, g_func.evaluar_vector(xs))

        ax_conv.plot(xs, xs, color="#444444", linestyle="--", linewidth=1.3, label="$y = x$")
        ax_conv.plot(xs, ys_g, color="#2ca02c", linewidth=2.0, label=f"$y = g(x) = {g_func.como_latex()}$")

        # Trazar trayectoria de telaraña (cobweb) hasta las primeras 15 iteraciones
        x_prev = x0
        cob_x = [x0]
        cob_y = [x0]
        for reg in historial[:15]:
            x_next = reg["xr"]
            cob_x.extend([x_prev, x_next])
            cob_y.extend([x_next, x_next])
            x_prev = x_next
        ax_conv.plot(cob_x, cob_y, color="#ff7f0e", linewidth=1.3, alpha=0.9, label="Trayectoria telaraña")
        ax_conv.scatter([x0], [x0], color="#1f77b4", s=45, zorder=5, label=f"$x_0 = {x0:g}$")

        raiz = resultado.get("raiz")
        if raiz is not None and math.isfinite(raiz):
            ax_conv.scatter([raiz], [raiz], color="#d62728", marker="*", s=150, zorder=6, label=f"Punto fijo $x_r \\approx {raiz:.6f}$")

        ax_conv.set_title("Diagrama de telaraña: $y = g(x)$ vs $y = x$")
        ax_conv.set_xlabel("$x$")
        ax_conv.set_ylabel("$y$")
        ax_conv.grid(True, alpha=0.35)
        ax_conv.legend(loc="best", fontsize=8)

    return graficar_solucion_metodo(
        titulo_metodo="Método de Punto Fijo",
        func=f_func,
        resultado=resultado,
        intervalo_base=(x0 - 1.5, x0 + 1.5),
        tol=tol,
        dibujar_extra=_dibujar_telarana,
        guardar_ruta=guardar_ruta,
        mostrar=mostrar,
    )


def main() -> None:
    """Punto de entrada interactivo para el método de Punto Fijo."""
    print("=== MÉTODO NUMÉRICO: PUNTO FIJO (x = g(x)) ===")
    x_sym = sp.Symbol("x", real=True)

    f_func: FuncionMatematica | None = None
    while True:
        f_txt = input(
            "Ingrese la función f(x) (ej: e^(-x) - x; o Enter si ingresará solo g(x)): "
        ).strip()
        if not f_txt:
            break
        try:
            f_func = parsear_funcion(f_txt)
            break
        except ValueError as err:
            print(f"Error: {err}")

    while True:
        prompt_g = (
            "Ingrese g(x) tal que x = g(x) (ej: e^(-x); Enter para usar x - f(x)): "
            if f_func is not None
            else "Ingrese g(x) tal que x = g(x) (ej: e^(-x)): "
        )
        g_txt = input(prompt_g).strip()
        if not g_txt:
            if f_func is not None:
                g_func = FuncionMatematica(f"x - ({f_func.como_texto()})", sp.simplify(x_sym - f_func.expr))
                break
            print("Error: debe ingresar g(x).")
            continue
        try:
            g_func = parsear_funcion(g_txt)
            break
        except ValueError as err:
            print(f"Error: {err}")

    if f_func is None:
        f_func = FuncionMatematica(f"({g_func.como_texto()}) - x", sp.simplify(g_func.expr - x_sym))

    x0 = leer_numero_interactivo("Valor inicial x_0: ")
    assert x0 is not None
    tol, max_iter = leer_parametros_iterativos()
    raiz_ex = leer_raiz_exacta_opcional()

    resultado = punto_fijo(
        g_func=g_func,
        x0=x0,
        f_func=f_func,
        tol=tol,
        max_iter=max_iter,
        raiz_exacta=raiz_ex,
        pasos_visibles=3,
        mostrar_pasos=True,
    )

    imprimir_resultados_finales(resultado, raiz_exacta_usuario=raiz_ex)
    ruta = leer_ruta_guardado_grafico("grafico_punto_fijo.png")
    graficar_punto_fijo(resultado, tol=tol, guardar_ruta=ruta, mostrar=True)


if __name__ == "__main__":
    main()
