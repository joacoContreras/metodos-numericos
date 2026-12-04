"""Método numérico de la Secante para localización de raíces.

A partir de una función f(x) y dos valores iniciales x_0 y x_1 (x_0 != x_1):
- Aproxima la derivada con una recta secante:
      x_{k+1} = x_k - f(x_k)*(x_k - x_{k-1}) / (f(x_k) - f(x_{k-1}))
- Imprime paso a paso las 3 primeras iteraciones
- Informa raíz encontrada, número de iteraciones, error absoluto, error porcentual
  y error exacto
- Genera un gráfico 2x2 con f(x), las rectas secantes de las primeras iteraciones,
  la convergencia de x_k y la evolución de los errores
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
)


def secante(
    func: FuncionMatematica,
    x0: float,
    x1: float,
    tol: float = TOL_DEFECTO,
    max_iter: int = MAX_ITER_DEFECTO,
    raiz_exacta: float | None = None,
    pasos_visibles: int = 3,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta el método de la Secante desde (x_0, x_1) hasta cumplir tol o max_iter."""
    if x0 == x1:
        raise ValueError("Los valores iniciales x_0 y x_1 deben ser distintos.")

    f0 = func.evaluar(x0)
    f1 = func.evaluar(x1)

    if abs(f0) <= TOL_CERO:
        res = {
            "estado": "raiz_exacta",
            "raiz": x0,
            "f_raiz": f0,
            "x0": x0,
            "x1": x1,
            "iteraciones": 0,
            "error_absoluto": 0.0,
            "error_porcentual": 0.0,
            "historial": [],
        }
        completar_errores_exactos(func, res, raiz_exacta_usuario=x0 if raiz_exacta is None else raiz_exacta)
        return res

    if abs(f1) <= TOL_CERO:
        res = {
            "estado": "raiz_exacta",
            "raiz": x1,
            "f_raiz": f1,
            "x0": x0,
            "x1": x1,
            "iteraciones": 0,
            "error_absoluto": 0.0,
            "error_porcentual": 0.0,
            "historial": [],
        }
        completar_errores_exactos(func, res, raiz_exacta_usuario=x1 if raiz_exacta is None else raiz_exacta)
        return res

    if mostrar_pasos:
        print(f"\nFunción: f(x) = {func.como_texto()}")
        print(f"Valores iniciales: x_0 = {x0:g} (f(x_0) = {f0:.6e}), x_1 = {x1:g} (f(x_1) = {f1:.6e})")
        print(f"Tolerancia: {tol:.2e} | Máximo de iteraciones: {max_iter}")
        print(f"\n=== PRIMERAS {min(pasos_visibles, max_iter)} ITERACIONES (PASO A PASO) ===")

    historial: list[dict] = []
    xa, fa = float(x0), float(f0)
    xb, fb = float(x1), float(f1)
    estado = "max_iter"

    for k in range(1, max_iter + 1):
        denom = fb - fa
        if abs(denom) <= TOL_CERO:
            estado = "denominador_nulo"
            if mostrar_pasos:
                print(f"\nIteración {k}: f(x_{k}) - f(x_{k - 1}) = 0; no se puede trazar la secante.")
            break

        x_nuevo = xb - fb * (xb - xa) / denom
        if not math.isfinite(x_nuevo) or abs(x_nuevo) > UMBRAL_DIVERGENCIA:
            estado = "divergente"
            if mostrar_pasos:
                print(f"\nDivergencia detectada en la iteración {k} (x_{k + 1} = {x_nuevo}).")
            break

        try:
            f_nuevo = func.evaluar(x_nuevo)
        except ValueError as err:
            estado = "error_dominio"
            if mostrar_pasos:
                print(f"\nError al evaluar f(x_{k + 1}) = {x_nuevo}: {err}")
            break

        err_abs = calcular_error_absoluto(x_nuevo, xb)
        err_pct = calcular_error_porcentual(x_nuevo, xb)
        err_ex_k, err_ex_pct_k = calcular_error_exacto(x_nuevo, raiz_exacta)

        historial.append(
            {
                "iteracion": k,
                "x_prev2": xa,
                "f_prev2": fa,
                "x_anterior": xb,
                "f_anterior": fb,
                "xr": x_nuevo,
                "fxr": f_nuevo,
                "error_absoluto": err_abs,
                "error_porcentual": err_pct,
                "error_exacto": err_ex_k,
                "error_exacto_pct": err_ex_pct_k,
            }
        )

        if mostrar_pasos and k <= pasos_visibles:
            print(f"\n--- Iteración {k} ---")
            print(f"  x_{{{k - 1}}} = {xa:.8f} | f(x_{{{k - 1}}}) = {fa:.8e}")
            print(f"  x_{{{k}}} = {xb:.8f} | f(x_{{{k}}}) = {fb:.8e}")
            print(
                f"  Secante          : x_{{{k + 1}}} = {xb:.8f} - ({fb:.6e})*({xb:.6f} - {xa:.6f}) "
                f"/ ({fb:.6e} - ({fa:.6e})) = {x_nuevo:.8f}"
            )
            print(f"  f(x_{{{k + 1}}})       = {f_nuevo:.8e}")
            ep_txt = f"{err_pct:.6e} %" if err_pct is not None else "Indefinido (x_{k+1} = 0)"
            ee_txt = f"{err_ex_k:.6e}" if err_ex_k is not None else "Se calculará al finalizar"
            print(f"  Error absoluto   : {err_abs:.6e}")
            print(f"  Error porcentual : {ep_txt}")
            print(f"  Error exacto     : {ee_txt}")

        if abs(f_nuevo) <= TOL_CERO:
            estado = "raiz_exacta"
            break
        if err_abs is not None and err_abs <= tol:
            estado = "convergido"
            break

        xa, fa = xb, fb
        xb, fb = x_nuevo, f_nuevo

        if mostrar_pasos and k == pasos_visibles and k < max_iter:
            print(
                "\n... (se mostraron las 3 primeras iteraciones; "
                "continuando hasta convergencia o máximo de iteraciones) ..."
            )

    if estado in {"divergente", "error_dominio"} or (estado == "denominador_nulo" and not historial):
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
        "x1": x1,
        "iteraciones": len(historial),
        "error_absoluto": ea_fin,
        "error_porcentual": ep_fin,
        "historial": historial,
    }
    completar_errores_exactos(func, resultado, raiz_exacta_usuario=raiz_exacta)
    return resultado


def graficar_secante(
    func: FuncionMatematica,
    resultado: dict,
    tol: float = TOL_DEFECTO,
    guardar_ruta: str | None = "grafico_secante.png",
    mostrar: bool = True,
) -> plt.Figure:
    """Genera el gráfico 2x2 del método de la Secante con rectas secantes, convergencia y errores."""
    x0: float = resultado["x0"]
    x1: float = resultado["x1"]
    historial = resultado.get("historial", [])

    def _dibujar_secantes(ax_func: plt.Axes, _ax_conv: plt.Axes, _xmin: float, _xmax: float) -> None:
        try:
            ax_func.scatter(
                [x0, x1],
                [func.evaluar(x0), func.evaluar(x1)],
                color="#2ca02c",
                s=45,
                zorder=5,
                label=f"Iniciales $x_0={x0:g}, x_1={x1:g}$",
            )
        except ValueError:
            pass

        colores = ["#2ca02c", "#9467bd", "#8c564b"]
        for idx, reg in enumerate(historial[:3]):
            c = colores[idx % len(colores)]
            xs_sec = [reg["x_prev2"], reg["x_anterior"], reg["xr"]]
            ys_sec = [reg["f_prev2"], reg["f_anterior"], 0.0]
            ax_func.plot(
                xs_sec,
                ys_sec,
                "--",
                color=c,
                linewidth=1.5,
                alpha=0.85,
                label=f"Secante iter. {reg['iteracion']}",
            )
            ax_func.plot([reg["xr"], reg["xr"]], [0.0, reg["fxr"]], ":", color="#ff7f0e", linewidth=1.1)

    return graficar_solucion_metodo(
        titulo_metodo="Método de la Secante",
        func=func,
        resultado=resultado,
        intervalo_base=(min(x0, x1), max(x0, x1)),
        tol=tol,
        dibujar_extra=_dibujar_secantes,
        guardar_ruta=guardar_ruta,
        mostrar=mostrar,
    )


def main() -> None:
    """Punto de entrada interactivo para el método de la Secante."""
    print("=== MÉTODO NUMÉRICO: SECANTE ===")
    func = leer_funcion_interactiva()
    x0 = leer_numero_interactivo("Primer valor inicial x_0: ")
    x1 = leer_numero_interactivo("Segundo valor inicial x_1: ")
    assert x0 is not None and x1 is not None
    tol, max_iter = leer_parametros_iterativos()
    raiz_ex = leer_raiz_exacta_opcional()

    try:
        resultado = secante(
            func,
            x0=x0,
            x1=x1,
            tol=tol,
            max_iter=max_iter,
            raiz_exacta=raiz_ex,
            pasos_visibles=3,
            mostrar_pasos=True,
        )
    except ValueError as err:
        print(f"\nError al ejecutar el método de la Secante: {err}")
        return

    imprimir_resultados_finales(resultado, raiz_exacta_usuario=raiz_ex)
    ruta = leer_ruta_guardado_grafico("grafico_secante.png")
    graficar_secante(func, resultado, tol=tol, guardar_ruta=ruta, mostrar=True)


if __name__ == "__main__":
    main()
