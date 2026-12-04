"""Método Gráfico de Localización de Raíces y Graficador General de Funciones.

Ofrece dos capacidades principales:
1. Graficar una función cualquiera f(x) (y funciones adicionales opcionales) en un
   intervalo [x_min, x_max], manejando discontinuidades/asíntotas, detectando
   cruces por cero aproximados, mostrando tabla de valores y exportando el gráfico.
2. Método Gráfico iterativo de localización de raíces: realiza un barrido inicial
   en [x_min, x_max] para detectar cambios de signo y refina visualmente haciendo
   zoom sucesivo por subdivisiones. Muestra paso a paso las 3 primeras
   iteraciones, la raíz encontrada, número de iteraciones, error absoluto,
   error porcentual, error exacto y un gráfico multipanel completo.
"""

from __future__ import annotations

import math
import os

import matplotlib.pyplot as plt
import numpy as np

from localizacion_raices_comun import (
    MAX_ITER_DEFECTO,
    TOL_CERO,
    TOL_DEFECTO,
    FuncionMatematica,
    _backend_es_interactivo,
    calcular_error_absoluto,
    calcular_error_exacto,
    calcular_error_porcentual,
    calcular_raiz_exacta_referencia,
    completar_errores_exactos,
    enmascarar_saltos,
    graficar_solucion_metodo,
    imprimir_resultados_finales,
    leer_funcion_interactiva,
    leer_numero_interactivo,
    leer_parametros_iterativos,
    leer_raiz_exacta_opcional,
    leer_ruta_guardado_grafico,
    parsear_funcion,
)


def _detectar_cruces_grilla(
    func: FuncionMatematica,
    xs: np.ndarray,
) -> list[tuple[float, float, float, float]]:
    """Detecta pares (x_i, x_{i+1}, f_i, f_{i+1}) con raíz exacta o cambio de signo."""
    ys = func.evaluar_vector(xs)
    cruces: list[tuple[float, float, float, float]] = []

    for i in range(len(xs) - 1):
        x0, x1 = float(xs[i]), float(xs[i + 1])
        y0, y1 = float(ys[i]), float(ys[i + 1])
        if not (math.isfinite(y0) and math.isfinite(y1)):
            continue
        if abs(y0) <= TOL_CERO:
            cruces.append((x0, x0, y0, y0))
        elif y0 * y1 < 0.0:
            # Filtrar saltos discontinuos tipo 1/x (ej. cambio de signo por asíntota vertical)
            xm = 0.5 * (x0 + x1)
            try:
                ym = func.evaluar(xm)
            except ValueError:
                continue
            if abs(ym) > 10.0 * max(abs(y0), abs(y1), 1.0):
                continue
            cruces.append((x0, x1, y0, y1))

    if len(xs) >= 1 and math.isfinite(float(ys[-1])) and abs(float(ys[-1])) <= TOL_CERO:
        xf = float(xs[-1])
        yf = float(ys[-1])
        cruces.append((xf, xf, yf, yf))

    return cruces


def _refinar_cruce_rapido(func: FuncionMatematica, a: float, b: float) -> float | None:
    """Refina un cambio de signo y verifica que sea una raíz real (no una asíntota)."""
    if a == b:
        try:
            return a if abs(func.evaluar(a)) <= 1e-4 else None
        except ValueError:
            return None
    lo, hi = a, b
    flo = func.evaluar(lo)
    fhi = func.evaluar(hi)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if abs(hi - lo) < 1e-12:
            break
        fmid = func.evaluar(mid)
        if abs(fmid) <= TOL_CERO:
            return mid
        if flo * fmid < 0.0:
            hi = mid
            fhi = fmid
        else:
            lo = mid
            flo = fmid
    r = 0.5 * (lo + hi)
    try:
        fr = func.evaluar(r)
    except ValueError:
        return None
    # En una asíntota vertical (como tan(pi/2)), |f(r)| crece en lugar de tender a 0
    if abs(fr) > max(1e-3, 0.5 * min(abs(flo), abs(fhi))):
        return None
    return r


def graficar_funcion_cualquiera(
    func: FuncionMatematica,
    x_min: float = -10.0,
    x_max: float = 10.0,
    funciones_extra: list[FuncionMatematica] | None = None,
    mostrar_derivada: bool = False,
    marcar_raices: bool = True,
    n_puntos_tabla: int = 11,
    puntos_evaluar: list[float] | None = None,
    guardar_ruta: str | None = "grafico_funcion.png",
    mostrar: bool = True,
) -> dict:
    """Grafica cualquier función f(x) en [x_min, x_max] con tabla y puntos destacados."""
    if x_min >= x_max:
        raise ValueError("Debe cumplirse x_min < x_max para graficar.")

    xs = np.linspace(x_min, x_max, 1200)
    ys = enmascarar_saltos(xs, func.evaluar_vector(xs))

    raices_detectadas: list[float] = []
    if marcar_raices:
        cruces = _detectar_cruces_grilla(func, xs)
        for a, b, _, _ in cruces:
            try:
                r = _refinar_cruce_rapido(func, a, b)
                if r is not None and not any(abs(r - prev) < 1e-4 for prev in raices_detectadas):
                    raices_detectadas.append(r)
            except ValueError:
                pass

    # Tabla de muestreo en consola
    xs_tabla = np.linspace(x_min, x_max, max(2, n_puntos_tabla))
    tabla: list[tuple[float, float | None]] = []
    print(f"\n=== GRÁFICA DE FUNCIÓN: f(x) = {func.como_texto()} ===")
    print(f"Dominio graficado: [{x_min:g}, {x_max:g}]")
    print("\n--- Tabla de valores de muestra ---")
    print(f"{'x':>14} | {'f(x)':>18}")
    print("-" * 36)
    for xv in xs_tabla:
        try:
            yv: float | None = func.evaluar(float(xv))
            y_txt = f"{yv:.8f}"
        except ValueError:
            yv = None
            y_txt = "No definida"
        tabla.append((float(xv), yv))
        print(f"{float(xv):>14.6f} | {y_txt:>18}")

    if raices_detectadas:
        print("\nCruces aproximados con el eje x detectados en el rango:")
        for idx, r in enumerate(raices_detectadas, start=1):
            print(f"  Raíz aprox. {idx}: x ≈ {r:.8f}")

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.axhline(0.0, color="#333333", linewidth=1.1)
    ax.axvline(0.0, color="#999999", linewidth=0.9, linestyle="--")

    ax.plot(xs, ys, color="#1f77b4", linewidth=2.3, label=f"$f(x) = {func.como_latex()}$")

    if mostrar_derivada:
        try:
            deriv = func.derivar()
            ys_d = enmascarar_saltos(xs, deriv.evaluar_vector(xs))
            ax.plot(
                xs,
                ys_d,
                color="#9467bd",
                linestyle="--",
                linewidth=1.6,
                label=f"$f'(x) = {deriv.como_latex()}$",
            )
        except Exception:
            pass

    if funciones_extra:
        colores = ["#2ca02c", "#ff7f0e", "#8c564b", "#e377c2"]
        for idx, f_ext in enumerate(funciones_extra):
            ys_ext = enmascarar_saltos(xs, f_ext.evaluar_vector(xs))
            ax.plot(
                xs,
                ys_ext,
                color=colores[idx % len(colores)],
                linewidth=1.8,
                linestyle="-.",
                label=f"$g_{{{idx + 1}}}(x) = {f_ext.como_latex()}$",
            )

    if raices_detectadas:
        ax.scatter(
            raices_detectadas,
            [0.0] * len(raices_detectadas),
            color="#d62728",
            marker="o",
            s=65,
            zorder=6,
            label="Raíces detectadas",
        )
        for r in raices_detectadas[:8]:
            ax.annotate(
                f"{r:.4g}",
                (r, 0.0),
                textcoords="offset points",
                xytext=(4, 8),
                fontsize=8,
                color="#a61c1c",
            )

    if puntos_evaluar:
        xs_eval = []
        ys_eval = []
        for xv in puntos_evaluar:
            try:
                yv = func.evaluar(xv)
                xs_eval.append(xv)
                ys_eval.append(yv)
            except ValueError:
                pass
        if xs_eval:
            ax.scatter(xs_eval, ys_eval, color="#ff7f0e", marker="D", s=55, zorder=7, label="Puntos evaluados")

    # Ajustar límite vertical razonable ante asíntotas
    finitos = ys[np.isfinite(ys)]
    if finitos.size > 10:
        p2, p98 = np.percentile(finitos, [2, 98])
        rango_robusto = max(1.0, p98 - p2)
        if np.max(finitos) - np.min(finitos) > 12.0 * rango_robusto:
            ax.set_ylim(p2 - 0.5 * rango_robusto, p98 + 0.5 * rango_robusto)

    ax.set_title(f"Gráfica de $f(x) = {func.como_latex()}$ en $[{x_min:g}, {x_max:g}]$", fontsize=12)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best", fontsize=9)

    if guardar_ruta:
        fig.savefig(guardar_ruta, dpi=150, bbox_inches="tight")
        print(f"\nGráfico guardado en: {os.path.abspath(guardar_ruta)}")

    if mostrar and _backend_es_interactivo():
        plt.show()

    return {
        "figura": fig,
        "tabla": tabla,
        "raices_detectadas": raices_detectadas,
    }


def metodo_grafico(
    func: FuncionMatematica,
    x_min: float,
    x_max: float,
    n_subdivisiones: int = 10,
    tol: float = TOL_DEFECTO,
    max_iter: int = MAX_ITER_DEFECTO,
    raiz_exacta: float | None = None,
    indice_cruce: int = 0,
    pasos_visibles: int = 3,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta el Método Gráfico iterativo (barrido por tabulación y zoom sucesivo)."""
    if x_min == x_max:
        raise ValueError("El dominio [x_min, x_max] debe tener extremos distintos.")
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if n_subdivisiones < 2:
        raise ValueError("Se requieren al menos 2 subdivisiones por iteración.")

    a0, b0 = x_min, x_max
    a, b = x_min, x_max
    historial: list[dict] = []
    xr_anterior: float | None = None
    estado = "max_iter"
    todos_cruces_iniciales: list[tuple[float, float, float, float]] = []

    if mostrar_pasos:
        print(f"\nFunción: f(x) = {func.como_texto()}")
        print(
            f"Dominio inicial: [{a0:g}, {b0:g}] | Subdivisiones por zoom: {n_subdivisiones} | "
            f"Tolerancia: {tol:.2e} | Máx. iteraciones: {max_iter}"
        )
        print(f"\n=== PRIMERAS {min(pasos_visibles, max_iter)} ITERACIONES (PASO A PASO) ===")

    raiz_ref_previa = raiz_exacta

    for k in range(1, max_iter + 1):
        xs_malla = np.linspace(a, b, n_subdivisiones + 1)
        cruces = _detectar_cruces_grilla(func, xs_malla)

        if k == 1:
            todos_cruces_iniciales = cruces

        if not cruces:
            if k == 1:
                estado = "sin_cambio_signo"
                if mostrar_pasos:
                    print("\n--- Iteración 1 (Barrido inicial) ---")
                    for xv in xs_malla:
                        try:
                            print(f"  x = {float(xv):>12.6f}  |  f(x) = {func.evaluar(float(xv)):>14.6e}")
                        except ValueError:
                            print(f"  x = {float(xv):>12.6f}  |  f(x) = No definida")
                    print("\nNo se detectó ningún cambio de signo en el dominio indicado.")
            break

        idx_sel = min(indice_cruce, len(cruces) - 1) if k == 1 else 0
        sub_a, sub_b, f_sub_a, f_sub_b = cruces[idx_sel]
        xr = 0.5 * (sub_a + sub_b)
        fxr = func.evaluar(xr)

        if k == 1 and raiz_ref_previa is None:
            raiz_ref_previa, _ = calcular_raiz_exacta_referencia(func, xr, intervalo=(sub_a, sub_b))

        err_abs = calcular_error_absoluto(xr, xr_anterior)
        err_pct = calcular_error_porcentual(xr, xr_anterior)
        cota_mitad = 0.5 * (sub_b - sub_a)
        err_ex_k, err_ex_pct_k = calcular_error_exacto(xr, raiz_ref_previa)

        historial.append(
            {
                "iteracion": k,
                "a": sub_a,
                "b": sub_b,
                "fa": f_sub_a,
                "fb": f_sub_b,
                "xr": xr,
                "fxr": fxr,
                "xs_malla": [float(v) for v in xs_malla],
                "error_absoluto": err_abs,
                "error_porcentual": err_pct,
                "cota_intervalo": cota_mitad,
                "error_exacto": err_ex_k,
                "error_exacto_pct": err_ex_pct_k,
            }
        )

        if mostrar_pasos and k <= pasos_visibles:
            paso_h = (b - a) / n_subdivisiones
            print(f"\n--- Iteración {k} (Zoom en [{a:.8f}, {b:.8f}], paso Δx = {paso_h:.4e}) ---")
            for xv in xs_malla:
                try:
                    yv_txt = f"{func.evaluar(float(xv)):>13.6e}"
                except ValueError:
                    yv_txt = "  No definida"
                print(f"  x = {float(xv):>13.8f}  |  f(x) = {yv_txt}")
            if k == 1 and len(cruces) > 1:
                print(f"  Aviso: se detectaron {len(cruces)} cruces; se sigue el cruce #{idx_sel + 1}.")
            print(f"  Subintervalo con cambio de signo: [{sub_a:.8f}, {sub_b:.8f}]")
            print(f"  Estimación gráfica x_r = ({sub_a:.8f} + {sub_b:.8f}) / 2 = {xr:.8f}")
            print(f"  Evaluación f(x_r)      = {fxr:.8e}")
            ea_txt = f"{err_abs:.6e}" if err_abs is not None else f"N/A en iter. 1 (cota = {cota_mitad:.6e})"
            ep_txt = f"{err_pct:.6e} %" if err_pct is not None else "N/A en iter. 1"
            ee_txt = f"{err_ex_k:.6e}" if err_ex_k is not None else "N/D"
            print(f"  Error absoluto         : {ea_txt}")
            print(f"  Error porcentual       : {ep_txt}")
            print(f"  Error exacto           : {ee_txt}")

        if abs(fxr) <= TOL_CERO or sub_a == sub_b:
            estado = "raiz_exacta"
            break
        if err_abs is not None and err_abs <= tol:
            estado = "convergido"
            break

        a, b = sub_a, sub_b
        xr_anterior = xr

        if mostrar_pasos and k == pasos_visibles and k < max_iter:
            print(
                "\n... (se mostraron las 3 primeras iteraciones; "
                "continuando el zoom hasta convergencia o máximo de iteraciones) ..."
            )

    if historial:
        ultimo = historial[-1]
        raiz_fin = ultimo["xr"]
        f_raiz_fin = ultimo["fxr"]
        ea_fin = ultimo["error_absoluto"]
        ep_fin = ultimo["error_porcentual"]
        cota_fin = ultimo["cota_intervalo"]
        intervalo_ref = (historial[0]["a"], historial[0]["b"])
    else:
        raiz_fin = None
        f_raiz_fin = None
        ea_fin = None
        ep_fin = None
        cota_fin = None
        intervalo_ref = (a0, b0)

    resultado = {
        "estado": estado,
        "raiz": raiz_fin,
        "f_raiz": f_raiz_fin,
        "iteraciones": len(historial),
        "error_absoluto": ea_fin,
        "error_porcentual": ep_fin,
        "cota_intervalo": cota_fin,
        "intervalo_inicial": (a0, b0),
        "cruces_iniciales": todos_cruces_iniciales,
        "historial": historial,
    }
    completar_errores_exactos(
        func,
        resultado,
        raiz_exacta_usuario=raiz_exacta,
        intervalo=intervalo_ref,
    )
    return resultado


def graficar_metodo_grafico(
    func: FuncionMatematica,
    resultado: dict,
    tol: float = TOL_DEFECTO,
    guardar_ruta: str | None = "grafico_metodo_grafico.png",
    mostrar: bool = True,
) -> plt.Figure:
    """Genera el gráfico multipanel del Método Gráfico (función, zoom, convergencia y errores)."""
    a0, b0 = resultado["intervalo_inicial"]
    historial = resultado.get("historial", [])

    def _dibujar_zoom(ax_func: plt.Axes, _ax_conv: plt.Axes, _xmin: float, _xmax: float) -> None:
        if historial:
            xs_m1 = np.array(historial[0]["xs_malla"], dtype=float)
            ys_m1 = func.evaluar_vector(xs_m1)
            ax_func.scatter(xs_m1, ys_m1, color="#2ca02c", s=30, alpha=0.75, zorder=4, label="Malla iteración 1")
            colores = ["#2ca02c", "#9467bd", "#8c564b"]
            for idx, reg in enumerate(historial[:3]):
                ax_func.axvspan(
                    reg["a"],
                    reg["b"],
                    color=colores[idx % len(colores)],
                    alpha=0.10 + 0.05 * idx,
                    label=f"Zoom iter. {reg['iteracion']} $[{reg['a']:.3g}, {reg['b']:.3g}]$",
                )

    return graficar_solucion_metodo(
        titulo_metodo="Método Gráfico",
        func=func,
        resultado=resultado,
        intervalo_base=(a0, b0),
        tol=tol,
        dibujar_extra=_dibujar_zoom,
        guardar_ruta=guardar_ruta,
        mostrar=mostrar,
    )


def _ejecutar_graficador_libre() -> None:
    """Flujo interactivo para graficar cualquier función matemática f(x)."""
    print("\n--- GRAFICADOR GENERAL DE FUNCIONES ---")
    func = leer_funcion_interactiva("Ingrese la función f(x) a graficar (ej: sin(x)*e^(-0.1x)): ")
    x_min = leer_numero_interactivo("Límite inferior x_min (Enter para -10): ", defecto=-10.0)
    x_max = leer_numero_interactivo("Límite superior x_max (Enter para 10): ", defecto=10.0)
    assert x_min is not None and x_max is not None

    extras: list[FuncionMatematica] = []
    while True:
        txt_extra = input(
            "¿Agregar otra función para comparar en el mismo gráfico? (ingrese expresión o Enter para continuar): "
        ).strip()
        if not txt_extra:
            break
        try:
            extras.append(parsear_funcion(txt_extra))
        except ValueError as err:
            print(f"Error: {err}")

    resp_deriv = input("¿Superponer también la derivada f'(x)? [s/N]: ").strip().lower()
    mostrar_deriv = resp_deriv in {"s", "si", "sí", "y", "yes"}

    ruta = leer_ruta_guardado_grafico("grafico_funcion.png")
    try:
        graficar_funcion_cualquiera(
            func,
            x_min=x_min,
            x_max=x_max,
            funciones_extra=extras or None,
            mostrar_derivada=mostrar_deriv,
            guardar_ruta=ruta,
            mostrar=True,
        )
    except ValueError as err:
        print(f"\nError al graficar la función: {err}")


def _ejecutar_metodo_grafico() -> None:
    """Flujo interactivo del Método Gráfico de localización de raíces."""
    print("\n--- LOCALIZACIÓN DE RAÍCES: MÉTODO GRÁFICO ---")
    func = leer_funcion_interactiva()
    x_min = leer_numero_interactivo("Límite inferior x_min (Enter para -5): ", defecto=-5.0)
    x_max = leer_numero_interactivo("Límite superior x_max (Enter para 5): ", defecto=5.0)
    assert x_min is not None and x_max is not None

    while True:
        sub_txt = input("Subdivisiones por zoom (Enter para 10): ").strip()
        if not sub_txt:
            n_sub = 10
            break
        try:
            n_sub = int(sub_txt)
            if n_sub < 2:
                print("Error: ingrese un entero >= 2.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número entero válido.")

    tol, max_iter = leer_parametros_iterativos()
    raiz_ex = leer_raiz_exacta_opcional()

    # Si hay múltiples cruces en la primera malla, permitir elegir cuál refinar
    lo, hi = min(x_min, x_max), max(x_min, x_max)
    cruces_ini = _detectar_cruces_grilla(func, np.linspace(lo, hi, n_sub + 1))
    indice_cruce = 0
    if len(cruces_ini) > 1:
        print(f"\nSe detectaron {len(cruces_ini)} intervalos con cambio de signo en [{lo:g}, {hi:g}]:")
        for idx, (ca, cb, _, _) in enumerate(cruces_ini, start=1):
            print(f"  {idx}. [{ca:.6f}, {cb:.6f}]")
        while True:
            sel = input(f"Seleccione el cruce a refinar (1-{len(cruces_ini)}, Enter para 1): ").strip()
            if not sel:
                break
            try:
                num = int(sel)
                if 1 <= num <= len(cruces_ini):
                    indice_cruce = num - 1
                    break
            except ValueError:
                pass
            print("Selección inválida.")

    try:
        resultado = metodo_grafico(
            func,
            x_min=lo,
            x_max=hi,
            n_subdivisiones=n_sub,
            tol=tol,
            max_iter=max_iter,
            raiz_exacta=raiz_ex,
            indice_cruce=indice_cruce,
            pasos_visibles=3,
            mostrar_pasos=True,
        )
    except ValueError as err:
        print(f"\nError al ejecutar el Método Gráfico: {err}")
        return

    imprimir_resultados_finales(resultado, raiz_exacta_usuario=raiz_ex)
    ruta = leer_ruta_guardado_grafico("grafico_metodo_grafico.png")
    graficar_metodo_grafico(func, resultado, tol=tol, guardar_ruta=ruta, mostrar=True)


def main() -> None:
    """Punto de entrada interactivo: graficador general y método gráfico de raíces."""
    print("=== MÉTODO GRÁFICO DE LOCALIZACIÓN DE RAÍCES Y GRAFICADOR ===")
    while True:
        print("\nSeleccione una opción:")
        print("  1. Graficar una función cualquiera f(x)")
        print("  2. Localizar raíces con el Método Gráfico (iteraciones, errores y gráficos)")
        print("  3. Salir")
        opcion = input("Opción [1/2/3]: ").strip()

        if opcion == "1":
            _ejecutar_graficador_libre()
        elif opcion == "2":
            _ejecutar_metodo_grafico()
        elif opcion in {"3", "salir", "q"}:
            break
        else:
            print("Opción no válida. Elija 1, 2 o 3.")


if __name__ == "__main__":
    main()
