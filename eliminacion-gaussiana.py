"""Método numérico de Eliminación Gaussiana con resolución paso a paso.

Permite al usuario ingresar una matriz ampliada [A | b], muestra cada etapa
de la eliminación hacia adelante y la sustitución hacia atrás, e informa:
- La solución encontrada
- El número de iteraciones realizadas
- El error exacto (absoluto) y el error porcentual (respecto a una solución
  exacta ingresada por el usuario o calculada con aritmética racional exacta)
"""

from __future__ import annotations

from fractions import Fraction
import math


def normalizar_cero(valor: float, tol: float = 1e-15) -> float:
    """Evita mostrar -0.0 o residuos numéricos menores a tol."""
    return 0.0 if abs(valor) < tol else valor


def parsear_numero(texto: str) -> Fraction:
    """Convierte un texto (entero, decimal o fracción 'a/b') en Fraction."""
    limpio = texto.strip().replace(",", ".")
    return Fraction(limpio)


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


def eliminacion_gaussiana_exacta(
    matriz_frac: list[list[Fraction]],
) -> list[Fraction] | None:
    """Resuelve el sistema con aritmética racional exacta (Fraction).

    Retorna None si el sistema no tiene solución única.
    """
    n = len(matriz_frac)
    a = [fila[:] for fila in matriz_frac]

    for k in range(n):
        pivote = next((i for i in range(k, n) if a[i][k] != 0), None)
        if pivote is None:
            return None
        if pivote != k:
            a[k], a[pivote] = a[pivote], a[k]

        for i in range(k + 1, n):
            if a[i][k] == 0:
                continue
            factor = a[i][k] / a[k][k]
            for j in range(k, n + 1):
                a[i][j] -= factor * a[k][j]

    solucion = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        if a[i][i] == 0:
            return None
        suma = sum(a[i][j] * solucion[j] for j in range(i + 1, n))
        solucion[i] = (a[i][n] - suma) / a[i][i]
    return solucion


def _clasificar_sistema_singular(
    a: list[list[float]], tol: float
) -> str:
    """Determina si un sistema singular es incompatible o indeterminado."""
    n = len(a)
    for i in range(n):
        todos_cero = all(abs(a[i][j]) <= tol for j in range(n))
        if todos_cero and abs(a[i][n]) > tol:
            return "incompatible"
    return "indeterminada"


def eliminacion_gaussiana(
    matriz: list[list[float]],
    tol: float = 1e-12,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta la eliminación gaussiana paso a paso sobre la matriz ampliada.

    Retorna un diccionario con estado, solución, conteo de iteraciones,
    intercambios de fila y matriz escalonada resultante.
    """
    n = len(matriz)
    a = [[float(val) for val in fila] for fila in matriz]

    iter_eliminacion = 0
    iter_sustitucion = 0
    intercambios = 0

    if mostrar_pasos:
        print("\n=== MATRIZ AMPLIADA INICIAL ===")
        print(formatear_matriz(a))
        print("\n=== FASE 1: ELIMINACIÓN HACIA ADELANTE ===")

    for k in range(n - 1):
        if mostrar_pasos:
            print(f"\n--- Etapa {k + 1} (pivote en columna {k + 1}) ---")

        if abs(a[k][k]) <= tol:
            fila_pivote = max(range(k, n), key=lambda r: abs(a[r][k]))
            if abs(a[fila_pivote][k]) <= tol:
                if mostrar_pasos:
                    print(
                        f"No hay pivote distinto de cero en la columna {k + 1}; "
                        "se continúa con la siguiente columna."
                    )
                continue

            a[k], a[fila_pivote] = a[fila_pivote], a[k]
            intercambios += 1
            if mostrar_pasos:
                print(
                    f"Intercambio de filas (pivote nulo): "
                    f"F{k + 1} <-> F{fila_pivote + 1}"
                )
                print(formatear_matriz(a))

        for i in range(k + 1, n):
            if abs(a[i][k]) <= tol:
                if mostrar_pasos:
                    print(
                        f"Fila F{i + 1}: el elemento en columna {k + 1} "
                        "ya es 0 (no requiere operación)."
                    )
                continue

            iter_eliminacion += 1
            factor = a[i][k] / a[k][k]
            if mostrar_pasos:
                print(
                    f"\nIteración {iter_eliminacion}: "
                    f"F{i + 1} <- F{i + 1} - ({factor:.6g}) * F{k + 1}"
                )

            a[i][k] = 0.0
            for j in range(k + 1, n + 1):
                a[i][j] = normalizar_cero(a[i][j] - factor * a[k][j], tol=1e-15)

            if mostrar_pasos:
                print(formatear_matriz(a))

    # Verificar si existe algún pivote nulo en la matriz triangular resultante
    tiene_pivote_nulo = any(abs(a[i][i]) <= tol for i in range(n))
    if tiene_pivote_nulo:
        estado = _clasificar_sistema_singular(a, tol)
        return {
            "estado": estado,
            "solucion": None,
            "iteraciones_eliminacion": iter_eliminacion,
            "iteraciones_sustitucion": iter_sustitucion,
            "iteraciones_totales": iter_eliminacion,
            "intercambios": intercambios,
            "matriz_escalonada": a,
        }

    if mostrar_pasos:
        print("\n=== FASE 2: SUSTITUCIÓN HACIA ATRÁS ===")

    solucion = [0.0] * n
    for i in range(n - 1, -1, -1):
        iter_sustitucion += 1
        terminos = [
            f"({a[i][j]:.4f})*({solucion[j]:.6f})"
            for j in range(i + 1, n)
        ]
        suma = sum(a[i][j] * solucion[j] for j in range(i + 1, n))
        solucion[i] = normalizar_cero((a[i][n] - suma) / a[i][i], tol=1e-15)

        if mostrar_pasos:
            expr_suma = " + ".join(terminos)
            numerador = (
                f"{a[i][n]:.4f} - [{expr_suma}]"
                if expr_suma
                else f"{a[i][n]:.4f}"
            )
            print(
                f"Iteración de sustitución {iter_sustitucion}: "
                f"x{i + 1} = ({numerador}) / ({a[i][i]:.4f}) = {solucion[i]:.8f}"
            )

    return {
        "estado": "unica",
        "solucion": solucion,
        "iteraciones_eliminacion": iter_eliminacion,
        "iteraciones_sustitucion": iter_sustitucion,
        "iteraciones_totales": iter_eliminacion + iter_sustitucion,
        "intercambios": intercambios,
        "matriz_escalonada": a,
    }


def calcular_errores(
    matriz_original: list[list[float]],
    solucion_aprox: list[float],
    solucion_exacta: list[float],
) -> dict:
    """Calcula errores exactos, porcentuales y residuales de la solución."""
    n = len(solucion_aprox)
    errores_por_variable = []

    for i in range(n):
        exacto = solucion_exacta[i]
        aprox = solucion_aprox[i]
        err_abs = abs(exacto - aprox)
        if exacto != 0.0:
            err_pct: float | None = (err_abs / abs(exacto)) * 100.0
        elif err_abs == 0.0:
            err_pct = 0.0
        else:
            err_pct = None

        errores_por_variable.append(
            {
                "variable": f"x{i + 1}",
                "exacto": exacto,
                "aproximado": aprox,
                "error_exacto": err_abs,
                "error_porcentual": err_pct,
            }
        )

    err_abs_max = max(item["error_exacto"] for item in errores_por_variable)
    err_abs_l2 = math.sqrt(
        sum(item["error_exacto"] ** 2 for item in errores_por_variable)
    )
    norma_exacta = math.sqrt(sum(val ** 2 for val in solucion_exacta))
    if norma_exacta != 0.0:
        err_pct_global: float | None = (err_abs_l2 / norma_exacta) * 100.0
    elif err_abs_l2 == 0.0:
        err_pct_global = 0.0
    else:
        err_pct_global = None

    # Error residual r = |Ax - b|
    residuos = []
    for fila in matriz_original:
        ax = sum(fila[j] * solucion_aprox[j] for j in range(n))
        residuos.append(abs(ax - fila[n]))
    residuo_max = max(residuos)
    residuo_l2 = math.sqrt(sum(r ** 2 for r in residuos))
    norma_b = math.sqrt(sum(fila[n] ** 2 for fila in matriz_original))
    residuo_pct = (
        (residuo_l2 / norma_b) * 100.0
        if norma_b != 0.0
        else (0.0 if residuo_l2 == 0.0 else None)
    )

    return {
        "por_variable": errores_por_variable,
        "error_exacto_max": err_abs_max,
        "error_exacto_l2": err_abs_l2,
        "error_porcentual_global": err_pct_global,
        "residuo_max": residuo_max,
        "residuo_l2": residuo_l2,
        "residuo_porcentual": residuo_pct,
    }


def leer_matriz_ampliada() -> tuple[list[list[Fraction]], list[list[float]]]:
    """Solicita al usuario las dimensiones y filas de la matriz ampliada."""
    while True:
        try:
            n = int(input("Ingrese el número de ecuaciones / incógnitas (n): ").strip())
            if n <= 0:
                print("Error: n debe ser un entero positivo.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número entero válido.")

    print(
        f"\nIngrese cada fila de la matriz ampliada ({n} filas, "
        f"con {n + 1} valores por fila separados por espacios)."
    )
    print("Puede usar enteros, decimales o fracciones (ej: 2 -1 0.5 1/3).\n")

    matriz_frac: list[list[Fraction]] = []
    for i in range(n):
        while True:
            entrada = input(f"Fila {i + 1}: ").strip()
            partes = entrada.replace(",", " ").split()
            if len(partes) != n + 1:
                print(
                    f"Error: se esperaban {n + 1} valores y se ingresaron {len(partes)}. "
                    "Intente nuevamente."
                )
                continue
            try:
                fila = [parsear_numero(p) for p in partes]
                matriz_frac.append(fila)
                break
            except ValueError:
                print("Error: asegúrese de ingresar solo números válidos.")

    matriz_float = [[float(val) for val in fila] for fila in matriz_frac]
    return matriz_frac, matriz_float


def leer_solucion_exacta(n: int) -> list[float] | None:
    """Permite ingresar opcionalmente la solución exacta conocida."""
    print(
        "\n¿Desea ingresar la solución exacta conocida para comparar errores?"
    )
    while True:
        entrada = input(
            f"Ingrese los {n} valores separados por espacios "
            "(o presione Enter para calcularla exactamente): "
        ).strip()
        if not entrada:
            return None

        partes = entrada.replace(",", " ").split()
        if len(partes) != n:
            print(f"Error: debe ingresar exactamente {n} valores.")
            continue
        try:
            return [float(parsear_numero(p)) for p in partes]
        except ValueError:
            print("Error: ingrese valores numéricos válidos.")


def imprimir_resultados(
    resultado: dict,
    matriz_frac: list[list[Fraction]],
    matriz_float: list[list[float]],
    solucion_exacta_usuario: list[float] | None,
) -> None:
    """Imprime la solución, número de iteraciones y métricas de error."""
    print("\n" + "=" * 55)
    print("RESULTADOS FINALES")
    print("=" * 55)

    print(
        f"Iteraciones de eliminación de filas : {resultado['iteraciones_eliminacion']}"
    )
    print(
        f"Iteraciones de sustitución atrás    : {resultado['iteraciones_sustitucion']}"
    )
    print(
        f"Total de iteraciones                : {resultado['iteraciones_totales']}"
    )
    print(f"Intercambios de filas (pivoteo)     : {resultado['intercambios']}")

    estado = resultado["estado"]
    if estado == "incompatible":
        print("\nEstado: El sistema es INCOMPATIBLE (no tiene solución).")
        return
    if estado == "indeterminada":
        print(
            "\nEstado: El sistema es COMPATIBLE INDETERMINADO "
            "(tiene infinitas soluciones)."
        )
        return

    sol_aprox = resultado["solucion"]
    sol_exacta_frac = eliminacion_gaussiana_exacta(matriz_frac)

    if solucion_exacta_usuario is not None:
        sol_exacta = solucion_exacta_usuario
        fuente_exacta = "ingresada por el usuario"
    elif sol_exacta_frac is not None:
        sol_exacta = [float(val) for val in sol_exacta_frac]
        fuente_exacta = "calculada con aritmética racional exacta"
    else:
        sol_exacta = sol_aprox
        fuente_exacta = "aproximada"

    print("\n--- Solución encontrada ---")
    for i, val in enumerate(sol_aprox):
        extra = (
            f"  (exacta: {sol_exacta_frac[i]})"
            if sol_exacta_frac is not None and solucion_exacta_usuario is None
            else ""
        )
        print(f"  x{i + 1} = {val:.10g}{extra}")

    errores = calcular_errores(matriz_float, sol_aprox, sol_exacta)
    print(f"\n--- Análisis de errores (referencia: {fuente_exacta}) ---")
    for item in errores["por_variable"]:
        pct_str = (
            f"{item['error_porcentual']:.6e} %"
            if item["error_porcentual"] is not None
            else "Indefinido (valor exacto = 0)"
        )
        print(
            f"  {item['variable']}: "
            f"Error exacto = {item['error_exacto']:.6e} | "
            f"Error porcentual = {pct_str}"
        )

    pct_global_str = (
        f"{errores['error_porcentual_global']:.6e} %"
        if errores["error_porcentual_global"] is not None
        else "Indefinido (norma exacta = 0)"
    )
    res_pct_str = (
        f"{errores['residuo_porcentual']:.6e} %"
        if errores["residuo_porcentual"] is not None
        else "Indefinido (||b|| = 0)"
    )

    print("\n--- Resumen global de errores ---")
    print(f"  Error exacto máximo (||e||_inf) : {errores['error_exacto_max']:.6e}")
    print(f"  Error exacto euclidiano (||e||_2): {errores['error_exacto_l2']:.6e}")
    print(f"  Error porcentual global         : {pct_global_str}")
    print(f"  Error residual máximo |Ax - b|  : {errores['residuo_max']:.6e}")
    print(f"  Error residual porcentual       : {res_pct_str}")


def main() -> None:
    """Punto de entrada interactivo del programa."""
    print("=== MÉTODO NUMÉRICO: ELIMINACIÓN GAUSSIANA ===")
    matriz_frac, matriz_float = leer_matriz_ampliada()
    solucion_exacta_usuario = leer_solucion_exacta(len(matriz_float))
    resultado = eliminacion_gaussiana(matriz_float, mostrar_pasos=True)
    imprimir_resultados(
        resultado, matriz_frac, matriz_float, solucion_exacta_usuario
    )


if __name__ == "__main__":
    main()
