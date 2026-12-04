"""Método numérico de Bisección para localización de raíces.

A partir de una función f(x) continua en un intervalo [a, b] con cambio de
signo f(a)*f(b) < 0:
- Muestra paso a paso las 3 primeras iteraciones (evaluaciones, cambio de signo,
  nuevo subintervalo, raíz aproximada y errores)
- Informa la raíz encontrada, el número de iteraciones, el error absoluto, el
  error porcentual y el error exacto (contra referencia del usuario o SymPy)
- Genera un gráfico 2x2 con f(x) y los intervalos, la convergencia de x_k y la
  evolución de los errores
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt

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
)


def biseccion(
    func: FuncionMatematica,
    a: float,
    b: float,
    tol: float = TOL_DEFECTO,
    max_iter: int = MAX_ITER_DEFECTO,
    raiz_exacta: float | None = None,
    pasos_visibles: int = 3,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta el método de Bisección en [a, b] hasta cumplir tol o max_iter."""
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
                "\n... (se mostraron las 3 primeras iteraciones; "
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
    func: FuncionMatematica,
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


def main() -> None:
    """Punto de entrada interactivo para el método de Bisección."""
    print("=== MÉTODO NUMÉRICO: BISECCIÓN ===")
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


if __name__ == "__main__":
    main()
