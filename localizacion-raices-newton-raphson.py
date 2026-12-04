"""Método numérico de Newton-Raphson para localización de raíces.

A partir de una función derivable f(x) y un punto inicial x_0:
- Calcula automáticamente f'(x) de manera simbólica con SymPy (o usa la ingresada
  por el usuario)
- Aplica x_k = x_{k-1} - f(x_{k-1}) / f'(x_{k-1})
- Imprime paso a paso las 3 primeras iteraciones
- Informa raíz encontrada, número de iteraciones, error absoluto, error porcentual
  y error exacto
- Genera un gráfico 2x2 con f(x), las rectas tangentes de las primeras
  iteraciones, la convergencia de x_k y la evolución de los errores
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt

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
    graficar_solucion_metodo,
    imprimir_resultados_finales,
    leer_funcion_interactiva,
    leer_numero_interactivo,
    leer_parametros_iterativos,
    leer_raiz_exacta_opcional,
    leer_ruta_guardado_grafico,
    parsear_funcion,
)


def newton_raphson(
    func: FuncionMatematica,
    x0: float,
    dfunc: FuncionMatematica | None = None,
    tol: float = TOL_DEFECTO,
    max_iter: int = MAX_ITER_DEFECTO,
    raiz_exacta: float | None = None,
    pasos_visibles: int = 3,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta el método de Newton-Raphson desde x_0 hasta cumplir tol o max_iter."""
    if dfunc is None:
        dfunc = func.derivar()

    if mostrar_pasos:
        print(f"\nFunción  : f(x)  = {func.como_texto()}")
        print(f"Derivada : f'(x) = {dfunc.como_texto()}")
        print(f"Valor inicial x_0 = {x0:g} | Tolerancia: {tol:.2e} | Máx. iteraciones: {max_iter}")
        print(f"\n=== PRIMERAS {min(pasos_visibles, max_iter)} ITERACIONES (PASO A PASO) ===")

    historial: list[dict] = []
    x_actual = float(x0)
    estado = "max_iter"

    try:
        fx0 = func.evaluar(x_actual)
    except ValueError as err:
        raise ValueError(f"No se pudo evaluar f(x_0): {err}") from err

    if abs(fx0) <= TOL_CERO:
        res = {
            "estado": "raiz_exacta",
            "raiz": x_actual,
            "f_raiz": fx0,
            "x0": x0,
            "dfunc": dfunc,
            "iteraciones": 0,
            "error_absoluto": 0.0,
            "error_porcentual": 0.0,
            "historial": [],
        }
        completar_errores_exactos(func, res, raiz_exacta_usuario=x_actual if raiz_exacta is None else raiz_exacta)
        return res

    for k in range(1, max_iter + 1):
        try:
            fx_prev = func.evaluar(x_actual)
            dfx_prev = dfunc.evaluar(x_actual)
        except ValueError as err:
            estado = "error_dominio"
            if mostrar_pasos:
                print(f"\nError en iteración {k}: {err}")
            break

        if abs(dfx_prev) <= TOL_CERO:
            estado = "derivada_nula"
            if mostrar_pasos:
                print(f"\nIteración {k}: f'({x_actual:.8f}) = 0; el método no puede continuar.")
            break

        x_nuevo = x_actual - (fx_prev / dfx_prev)
        if not math.isfinite(x_nuevo) or abs(x_nuevo) > UMBRAL_DIVERGENCIA:
            estado = "divergente"
            if mostrar_pasos:
                print(f"\nDivergencia detectada en la iteración {k} (x_{k} = {x_nuevo}).")
            break

        try:
            fx_nuevo = func.evaluar(x_nuevo)
        except ValueError as err:
            estado = "error_dominio"
            if mostrar_pasos:
                print(f"\nError al evaluar f(x_{k}) = {x_nuevo}: {err}")
            break

        err_abs = calcular_error_absoluto(x_nuevo, x_actual)
        err_pct = calcular_error_porcentual(x_nuevo, x_actual)
        err_ex_k, err_ex_pct_k = calcular_error_exacto(x_nuevo, raiz_exacta)

        historial.append(
            {
                "iteracion": k,
                "x_anterior": x_actual,
                "fx_anterior": fx_prev,
                "dfx_anterior": dfx_prev,
                "xr": x_nuevo,
                "fxr": fx_nuevo,
                "error_absoluto": err_abs,
                "error_porcentual": err_pct,
                "error_exacto": err_ex_k,
                "error_exacto_pct": err_ex_pct_k,
            }
        )

        if mostrar_pasos and k <= pasos_visibles:
            print(f"\n--- Iteración {k} ---")
            print(f"  x_{{{k - 1}}}           = {x_actual:.8f}")
            print(f"  f(x_{{{k - 1}}})        = {fx_prev:.8e}")
            print(f"  f'(x_{{{k - 1}}})       = {dfx_prev:.8e}")
            print(
                f"  Fórmula          : x_{{{k}}} = {x_actual:.8f} - ({fx_prev:.6e}) / ({dfx_prev:.6e}) "
                f"= {x_nuevo:.8f}"
            )
            print(f"  f(x_{{{k}}})         = {fx_nuevo:.8e}")
            ep_txt = f"{err_pct:.6e} %" if err_pct is not None else "Indefinido (x_k = 0)"
            ee_txt = f"{err_ex_k:.6e}" if err_ex_k is not None else "Se calculará al finalizar"
            print(f"  Error absoluto   : {err_abs:.6e}")
            print(f"  Error porcentual : {ep_txt}")
            print(f"  Error exacto     : {ee_txt}")

        x_actual = x_nuevo

        if abs(fx_nuevo) <= TOL_CERO:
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

    if estado in {"divergente", "error_dominio"} or (estado == "derivada_nula" and not historial):
        raiz_fin = None
        f_raiz_fin = None
        ea_fin = None
        ep_fin = None
    else:
        ultimo = historial[-1]
        raiz_fin = ultimo["xr"]
        f_raiz_fin = ultimo["fxr"]
        ea_fin = ultimo["error_absoluto"]
        ep_fin = ultimo["error_porcentual"]

    resultado = {
        "estado": estado,
        "raiz": raiz_fin,
        "f_raiz": f_raiz_fin,
        "x0": x0,
        "dfunc": dfunc,
        "iteraciones": len(historial),
        "error_absoluto": ea_fin,
        "error_porcentual": ep_fin,
        "historial": historial,
    }
    completar_errores_exactos(func, resultado, raiz_exacta_usuario=raiz_exacta)
    return resultado


def graficar_newton_raphson(
    func: FuncionMatematica,
    resultado: dict,
    tol: float = TOL_DEFECTO,
    guardar_ruta: str | None = "grafico_newton_raphson.png",
    mostrar: bool = True,
) -> plt.Figure:
    """Genera el gráfico 2x2 de Newton-Raphson con rectas tangentes, convergencia y errores."""
    x0: float = resultado["x0"]
    historial = resultado.get("historial", [])

    def _dibujar_tangentes(ax_func: plt.Axes, _ax_conv: plt.Axes, _xmin: float, _xmax: float) -> None:
        try:
            fx0 = func.evaluar(x0)
            ax_func.scatter([x0], [fx0], color="#2ca02c", s=50, zorder=5, label=f"$x_0 = {x0:g}$")
        except ValueError:
            pass

        colores = ["#2ca02c", "#9467bd", "#8c564b"]
        for idx, reg in enumerate(historial[:3]):
            c = colores[idx % len(colores)]
            xp = reg["x_anterior"]
            fxp = reg["fx_anterior"]
            xn = reg["xr"]
            ax_func.plot([xp, xp], [0.0, fxp], ":", color=c, linewidth=1.1, alpha=0.8)
            ax_func.plot(
                [xp, xn],
                [fxp, 0.0],
                "--",
                color=c,
                linewidth=1.6,
                alpha=0.9,
                label=f"Tangente iter. {reg['iteracion']}",
            )
            ax_func.scatter([xp], [fxp], color=c, s=32, zorder=5)

    return graficar_solucion_metodo(
        titulo_metodo="Método de Newton-Raphson",
        func=func,
        resultado=resultado,
        intervalo_base=(x0 - 1.0, x0 + 1.0),
        tol=tol,
        dibujar_extra=_dibujar_tangentes,
        guardar_ruta=guardar_ruta,
        mostrar=mostrar,
    )


def main() -> None:
    """Punto de entrada interactivo para el método de Newton-Raphson."""
    print("=== MÉTODO NUMÉRICO: NEWTON-RAPHSON ===")
    func = leer_funcion_interactiva()

    dfunc: FuncionMatematica | None = None
    while True:
        df_txt = input(
            "Ingrese f'(x) manualmente (Enter para calcularla automáticamente con SymPy): "
        ).strip()
        if not df_txt:
            dfunc = func.derivar()
            break
        try:
            dfunc = parsear_funcion(df_txt)
            break
        except ValueError as err:
            print(f"Error: {err}")

    x0 = leer_numero_interactivo("Valor inicial x_0: ")
    assert x0 is not None
    tol, max_iter = leer_parametros_iterativos()
    raiz_ex = leer_raiz_exacta_opcional()

    try:
        resultado = newton_raphson(
            func,
            x0=x0,
            dfunc=dfunc,
            tol=tol,
            max_iter=max_iter,
            raiz_exacta=raiz_ex,
            pasos_visibles=3,
            mostrar_pasos=True,
        )
    except ValueError as err:
        print(f"\nError al ejecutar Newton-Raphson: {err}")
        return

    imprimir_resultados_finales(resultado, raiz_exacta_usuario=raiz_ex)
    ruta = leer_ruta_guardado_grafico("grafico_newton_raphson.png")
    graficar_newton_raphson(func, resultado, tol=tol, guardar_ruta=ruta, mostrar=True)


if __name__ == "__main__":
    main()
