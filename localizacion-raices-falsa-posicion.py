"""Método numérico de Falsa Posición (Regula Falsi) para localización de raíces.

A partir de una función f(x) continua en [a, b] con f(a)*f(b) < 0:
- Calcula cada aproximación trazando la cuerda entre (a, f(a)) y (b, f(b)):
      x_r = (a*f(b) - b*f(a)) / (f(b) - f(a))
- Imprime paso a paso las 3 primeras iteraciones
- Informa raíz encontrada, número de iteraciones, error absoluto, error porcentual
  y error exacto
- Genera un gráfico 2x2 con f(x), las cuerdas de las primeras iteraciones, la
  convergencia de x_k y la evolución de los errores
"""

from __future__ import annotations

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


def falsa_posicion(
    func: FuncionMatematica,
    a: float,
    b: float,
    tol: float = TOL_DEFECTO,
    max_iter: int = MAX_ITER_DEFECTO,
    raiz_exacta: float | None = None,
    pasos_visibles: int = 3,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta el método de Falsa Posición en [a, b] hasta cumplir tol o max_iter."""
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
        denom = fb - fa
        if abs(denom) <= TOL_CERO:
            estado = "denominador_nulo"
            if mostrar_pasos:
                print(f"\nIteración {k}: f(b) - f(a) = 0; no se puede dividir.")
            break

        xr = (a * fb - b * fa) / denom
        fxr = func.evaluar(xr)
        err_abs = calcular_error_absoluto(xr, xr_anterior)
        err_pct = calcular_error_porcentual(xr, xr_anterior)
        err_ex_k, err_ex_pct_k = calcular_error_exacto(xr, raiz_ref_previa)

        producto = fa * fxr
        if abs(fxr) <= TOL_CERO:
            decision = "f(x_r) = 0 -> se encontró la raíz exacta"
        elif producto < 0.0:
            decision = f"f(a)*f(x_r) = {producto:.4e} < 0 -> nuevo intervalo [{a:.6f}, {xr:.6f}]"
        else:
            decision = f"f(a)*f(x_r) = {producto:.4e} > 0 -> nuevo intervalo [{xr:.6f}, {b:.6f}]"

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
                "error_exacto": err_ex_k,
                "error_exacto_pct": err_ex_pct_k,
            }
        )

        if mostrar_pasos and k <= pasos_visibles:
            print(f"\n--- Iteración {k} ---")
            print(f"  Intervalo actual : [{a:.8f}, {b:.8f}]")
            print(f"  Evaluaciones     : f(a) = {fa:.8f} | f(b) = {fb:.8f}")
            print(
                f"  Cuerda Regula Falsi: x_r = ({a:.6f}*({fb:.6f}) - {b:.6f}*({fa:.6f})) "
                f"/ ({fb:.6f} - ({fa:.6f})) = {xr:.8f}"
            )
            print(f"  Evaluación f(x_r): f({xr:.8f}) = {fxr:.8e}")
            print(f"  Decisión         : {decision}")
            ea_txt = f"{err_abs:.6e}" if err_abs is not None else "N/A en iter. 1"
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
            b = xr
            fb = fxr
        else:
            a = xr
            fa = fxr
        xr_anterior = xr

        if mostrar_pasos and k == pasos_visibles and k < max_iter:
            print(
                "\n... (se mostraron las 3 primeras iteraciones; "
                "continuando hasta convergencia o máximo de iteraciones) ..."
            )

    if historial:
        ultimo = historial[-1]
        raiz_fin = ultimo["xr"]
        f_raiz_fin = ultimo["fxr"]
        ea_fin = ultimo["error_absoluto"]
        ep_fin = ultimo["error_porcentual"]
    else:
        raiz_fin = None
        f_raiz_fin = None
        ea_fin = None
        ep_fin = None

    resultado = {
        "estado": estado,
        "raiz": raiz_fin,
        "f_raiz": f_raiz_fin,
        "iteraciones": len(historial),
        "error_absoluto": ea_fin,
        "error_porcentual": ep_fin,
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


def graficar_falsa_posicion(
    func: FuncionMatematica,
    resultado: dict,
    tol: float = TOL_DEFECTO,
    guardar_ruta: str | None = "grafico_falsa_posicion.png",
    mostrar: bool = True,
) -> plt.Figure:
    """Genera el gráfico multipanel del método de Falsa Posición con las cuerdas."""
    a0, b0 = resultado["intervalo_inicial"]
    historial = resultado.get("historial", [])

    def _dibujar_cuerdas(ax_func: plt.Axes, _ax_conv: plt.Axes, _xmin: float, _xmax: float) -> None:
        colores = ["#2ca02c", "#9467bd", "#8c564b"]
        for idx, reg in enumerate(historial[:3]):
            c = colores[idx % len(colores)]
            ax_func.plot(
                [reg["a"], reg["b"]],
                [reg["fa"], reg["fb"]],
                "--",
                color=c,
                linewidth=1.5,
                alpha=0.85,
                label=f"Cuerda iter. {reg['iteracion']}",
            )
            ax_func.scatter([reg["a"], reg["b"]], [reg["fa"], reg["fb"]], color=c, s=28, alpha=0.8)
            ax_func.plot(
                [reg["xr"], reg["xr"]],
                [0.0, reg["fxr"]],
                ":",
                color="#ff7f0e",
                linewidth=1.1,
            )

    return graficar_solucion_metodo(
        titulo_metodo="Método de Falsa Posición (Regula Falsi)",
        func=func,
        resultado=resultado,
        intervalo_base=(a0, b0),
        tol=tol,
        dibujar_extra=_dibujar_cuerdas,
        guardar_ruta=guardar_ruta,
        mostrar=mostrar,
    )


def main() -> None:
    """Punto de entrada interactivo para el método de Falsa Posición."""
    print("=== MÉTODO NUMÉRICO: FALSA POSICIÓN (REGULA FALSI) ===")
    func = leer_funcion_interactiva()
    a = leer_numero_interactivo("Extremo inferior a: ")
    b = leer_numero_interactivo("Extremo superior b: ")
    assert a is not None and b is not None
    tol, max_iter = leer_parametros_iterativos()
    raiz_ex = leer_raiz_exacta_opcional()

    try:
        resultado = falsa_posicion(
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
        print(f"\nError al ejecutar Falsa Posición: {err}")
        return

    imprimir_resultados_finales(resultado, raiz_exacta_usuario=raiz_ex)
    ruta = leer_ruta_guardado_grafico("grafico_falsa_posicion.png")
    graficar_falsa_posicion(func, resultado, tol=tol, guardar_ruta=ruta, mostrar=True)


if __name__ == "__main__":
    main()
