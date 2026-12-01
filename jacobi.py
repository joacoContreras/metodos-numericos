"""Método numérico de Jacobi para sistemas de ecuaciones lineales.

Permite al usuario ingresar una matriz ampliada [A | b], muestra la matriz
inicial y las 3 primeras iteraciones paso a paso, e informa:
- La solución encontrada y el estado de convergencia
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


def es_diagonalmente_dominante(matriz: list[list[float]]) -> bool:
    """Verifica si la matriz A es estrictamente diagonalmente dominante."""
    n = len(matriz)
    for i in range(n):
        diag = abs(matriz[i][i])
        suma_otros = sum(abs(matriz[i][j]) for j in range(n) if j != i)
        if diag <= suma_otros:
            return False
    return True


def buscar_permutacion_diagonal(
    matriz: list[list[float]], tol: float = 1e-15
) -> list[int] | None:
    """Busca una permutación de filas sin ceros en la diagonal.

    Prioriza filas donde el elemento diagonal domine sobre el resto de la fila.
    Retorna los índices de fila reordenados, o None si no existe permutación válida.
    """
    n = len(matriz)
    usadas = [False] * n
    orden = [-1] * n

    def puntaje(fila_idx: int, col: int) -> tuple[int, float]:
        diag = abs(matriz[fila_idx][col])
        otros = sum(abs(matriz[fila_idx][j]) for j in range(n) if j != col)
        es_dom = 1 if diag > otros else 0
        ratio = diag / otros if otros > 0 else float("inf")
        return (es_dom, ratio)

    def backtrack(col: int) -> bool:
        if col == n:
            return True
        candidatas = [
            r for r in range(n) if not usadas[r] and abs(matriz[r][col]) > tol
        ]
        candidatas.sort(key=lambda r: puntaje(r, col), reverse=True)
        for r in candidatas:
            usadas[r] = True
            orden[col] = r
            if backtrack(col + 1):
                return True
            usadas[r] = False
        return False

    return orden if backtrack(0) else None


def aplicar_permutacion(
    matriz_frac: list[list[Fraction]],
    matriz_float: list[list[float]],
    orden: list[int],
) -> tuple[list[list[Fraction]], list[list[float]]]:
    """Reordena las filas de ambas matrices según el orden dado."""
    return (
        [matriz_frac[i][:] for i in orden],
        [matriz_float[i][:] for i in orden],
    )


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


def _error_iterativo_porcentual(
    x_actual: list[float], x_anterior: list[float]
) -> float | None:
    """Calcula el error relativo porcentual máximo entre dos iteraciones."""
    errores_rel = []
    for nuevo, viejo in zip(x_actual, x_anterior):
        diff = abs(nuevo - viejo)
        if nuevo != 0.0:
            errores_rel.append((diff / abs(nuevo)) * 100.0)
        elif diff == 0.0:
            errores_rel.append(0.0)
        else:
            return None
    return max(errores_rel) if errores_rel else 0.0


def _descripcion_relajacion(omega: float) -> str:
    """Describe el régimen de relajación según el valor de omega."""
    if math.isclose(omega, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return f"Sin relajación (ω = {omega:g})"
    if omega < 1.0:
        return f"Subrelajación (ω = {omega:g})"
    return f"Sobrerelajación (ω = {omega:g})"


def jacobi(
    matriz: list[list[float]],
    x0: list[float] | None = None,
    tol: float = 1e-6,
    max_iter: int = 100,
    omega: float = 1.0,
    pasos_visibles: int = 3,
    mostrar_pasos: bool = True,
) -> dict:
    """Ejecuta el método iterativo de Jacobi sobre la matriz ampliada.

    Todas las componentes x_i^(k) se calculan usando exclusivamente x^(k-1).
    Con ω = 1.0 ejecuta Jacobi estándar; opcionalmente permite relajación ω ∈ (0, 2).
    Muestra las primeras `pasos_visibles` iteraciones paso a paso.
    """
    if not (0.0 < omega < 2.0):
        raise ValueError("El factor de relajación omega debe estar en (0, 2).")

    n = len(matriz)
    if any(abs(matriz[i][i]) <= 1e-15 for i in range(n)):
        return {
            "estado": "diagonal_nula",
            "solucion": None,
            "iteraciones": 0,
            "omega": omega,
            "error_iterativo_max": None,
            "error_iterativo_pct": None,
        }

    usar_relajacion = not math.isclose(omega, 1.0, rel_tol=0.0, abs_tol=1e-12)
    x_anterior = [float(v) for v in x0] if x0 is not None else [0.0] * n

    if mostrar_pasos:
        print("\n=== MATRIZ AMPLIADA ===")
        print(formatear_matriz(matriz))
        x0_txt = ", ".join(f"{val:.6f}" for val in x_anterior)
        print(f"\nVector inicial x^(0) = [{x0_txt}]")
        print(
            f"Tolerancia: {tol:.2e} | Máximo de iteraciones: {max_iter} | "
            f"{_descripcion_relajacion(omega)}"
        )
        print(f"\n=== PRIMERAS {min(pasos_visibles, max_iter)} ITERACIONES ===")

    err_iter_max = float("inf")
    err_iter_pct: float | None = None
    divergente = False

    for k in range(1, max_iter + 1):
        x_nuevo = [0.0] * n
        mostrar_esta = mostrar_pasos and k <= pasos_visibles

        if mostrar_esta:
            print(f"\n--- Iteración {k} ---")

        for i in range(n):
            suma = 0.0
            terminos = []
            for j in range(n):
                if j == i:
                    continue
                suma += matriz[i][j] * x_anterior[j]
                if mostrar_esta:
                    terminos.append(
                        f"({matriz[i][j]:.4f})*({x_anterior[j]:.6f})"
                    )

            val_jacobi = (matriz[i][n] - suma) / matriz[i][i]
            nuevo_val = (
                omega * val_jacobi + (1.0 - omega) * x_anterior[i]
                if usar_relajacion
                else val_jacobi
            )
            if not math.isfinite(nuevo_val) or abs(nuevo_val) > 1e15:
                divergente = True
                break

            x_nuevo[i] = normalizar_cero(nuevo_val, tol=1e-15)
            if mostrar_esta:
                expr_suma = " + ".join(terminos)
                numerador = (
                    f"{matriz[i][n]:.4f} - [{expr_suma}]"
                    if expr_suma
                    else f"{matriz[i][n]:.4f}"
                )
                if usar_relajacion:
                    print(
                        f"  x{i + 1}^({k}) [Jacobi] = ({numerador}) / ({matriz[i][i]:.4f}) "
                        f"= {val_jacobi:.8f}"
                    )
                    print(
                        f"  x{i + 1}^({k}) [relajado] = {omega:g}*({val_jacobi:.8f}) + "
                        f"({1.0 - omega:g})*({x_anterior[i]:.8f}) = {x_nuevo[i]:.8f}"
                    )
                else:
                    print(
                        f"  x{i + 1}^({k}) = ({numerador}) / ({matriz[i][i]:.4f}) "
                        f"= {x_nuevo[i]:.8f}"
                    )

        if divergente:
            if mostrar_pasos:
                print(f"\nDivergencia detectada en la iteración {k}.")
            return {
                "estado": "divergente",
                "solucion": None,
                "iteraciones": k,
                "omega": omega,
                "error_iterativo_max": None,
                "error_iterativo_pct": None,
            }

        err_iter_max = max(abs(x_nuevo[i] - x_anterior[i]) for i in range(n))
        err_iter_pct = _error_iterativo_porcentual(x_nuevo, x_anterior)

        if mostrar_esta:
            vec_txt = ", ".join(f"{val:.6f}" for val in x_nuevo)
            pct_txt = (
                f"{err_iter_pct:.6e} %"
                if err_iter_pct is not None
                else "Indefinido"
            )
            print(f"  x^({k}) = [{vec_txt}]")
            print(
                f"  Error iterativo ||x^({k}) - x^({k - 1})||_inf = {err_iter_max:.6e} | "
                f"Error aprox. porcentual = {pct_txt}"
            )

        if err_iter_max <= tol:
            return {
                "estado": "convergido",
                "solucion": x_nuevo,
                "iteraciones": k,
                "omega": omega,
                "error_iterativo_max": err_iter_max,
                "error_iterativo_pct": err_iter_pct,
            }

        x_anterior = x_nuevo

        if mostrar_pasos and k == pasos_visibles and k < max_iter:
            print(
                "\n... (se mostraron las 3 primeras iteraciones; "
                "continuando hasta convergencia o máximo de iteraciones) ..."
            )

    return {
        "estado": "max_iter",
        "solucion": x_anterior,
        "iteraciones": max_iter,
        "omega": omega,
        "error_iterativo_max": err_iter_max,
        "error_iterativo_pct": err_iter_pct,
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
    print("Puede usar enteros, decimales o fracciones (ej: 4 -1 0 3).\n")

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


def leer_vector_inicial(n: int) -> list[float]:
    """Permite ingresar el vector inicial x^(0), o usar ceros por defecto."""
    while True:
        entrada = input(
            f"\nIngrese el vector inicial x^(0) de {n} valores "
            "(Enter para usar ceros): "
        ).strip()
        if not entrada:
            return [0.0] * n

        partes = entrada.replace(",", " ").split()
        if len(partes) != n:
            print(f"Error: debe ingresar exactamente {n} valores.")
            continue
        try:
            return [float(parsear_numero(p)) for p in partes]
        except ValueError:
            print("Error: ingrese valores numéricos válidos.")


def leer_parametros() -> tuple[float, int, float]:
    """Solicita tolerancia, máximo de iteraciones y factor de relajación ω."""
    while True:
        tol_txt = input("Tolerancia (Enter para 1e-6): ").strip()
        if not tol_txt:
            tol = 1e-6
            break
        try:
            tol = float(tol_txt.replace(",", "."))
            if tol <= 0:
                print("Error: la tolerancia debe ser mayor que 0.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número válido (ej: 1e-6 o 0.001).")

    while True:
        max_txt = input("Máximo de iteraciones (Enter para 100): ").strip()
        if not max_txt:
            max_iter = 100
            break
        try:
            max_iter = int(max_txt)
            if max_iter <= 0:
                print("Error: el máximo de iteraciones debe ser positivo.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número entero válido.")

    while True:
        omega_txt = input(
            "Factor de relajación ω (0 < ω < 2; Enter para 1.0 = sin relajación): "
        ).strip()
        if not omega_txt:
            omega = 1.0
            break
        try:
            omega = float(parsear_numero(omega_txt))
            if not (0.0 < omega < 2.0):
                print("Error: ω debe ser mayor que 0 y menor que 2.")
                continue
            break
        except ValueError:
            print("Error: ingrese un número válido (ej: 0.8, 1.2 o 6/5).")

    return tol, max_iter, omega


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

    estado = resultado["estado"]
    estados_texto = {
        "convergido": "Convergió dentro de la tolerancia",
        "max_iter": "Se alcanzó el máximo de iteraciones sin cumplir tolerancia",
        "divergente": "El método divergió",
        "diagonal_nula": "Hay ceros en la diagonal que impiden dividir",
    }
    print(f"Estado                              : {estados_texto[estado]}")
    print(f"Número de iteraciones               : {resultado['iteraciones']}")
    print(
        f"Relajación                          : "
        f"{_descripcion_relajacion(resultado['omega'])}"
    )

    if resultado["error_iterativo_max"] is not None:
        pct_it = (
            f"{resultado['error_iterativo_pct']:.6e} %"
            if resultado["error_iterativo_pct"] is not None
            else "Indefinido"
        )
        print(
            f"Error iterativo final ||x^(k)-x^(k-1)|| : "
            f"{resultado['error_iterativo_max']:.6e}"
        )
        print(f"Error porcentual iterativo final    : {pct_it}")

    sol_aprox = resultado["solucion"]
    if sol_aprox is None:
        return

    sol_exacta_frac = eliminacion_gaussiana_exacta(matriz_frac)
    if solucion_exacta_usuario is not None:
        sol_exacta = solucion_exacta_usuario
        fuente_exacta = "ingresada por el usuario"
    elif sol_exacta_frac is not None:
        sol_exacta = [float(val) for val in sol_exacta_frac]
        fuente_exacta = "calculada con aritmética racional exacta"
    else:
        sol_exacta = sol_aprox
        fuente_exacta = "sin referencia exacta (sistema singular)"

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
    print("=== MÉTODO NUMÉRICO: JACOBI ===")
    matriz_frac, matriz_float = leer_matriz_ampliada()
    n = len(matriz_float)

    if any(abs(matriz_float[i][i]) <= 1e-15 for i in range(n)):
        orden = buscar_permutacion_diagonal(matriz_float)
        if orden is None:
            print(
                "\nError: existen ceros en la diagonal y no es posible "
                "reordenar las filas para evitarlos."
            )
            return
        print(
            "\nAviso: se reordenaron las filas automáticamente para evitar "
            f"ceros en la diagonal (orden: {[idx + 1 for idx in orden]})."
        )
        matriz_frac, matriz_float = aplicar_permutacion(
            matriz_frac, matriz_float, orden
        )

    if not es_diagonalmente_dominante(matriz_float):
        print(
            "\nAdvertencia: la matriz no es estrictamente diagonalmente dominante; "
            "la convergencia no está garantizada."
        )
        orden = buscar_permutacion_diagonal(matriz_float)
        if orden is not None:
            cand_frac, cand_float = aplicar_permutacion(
                matriz_frac, matriz_float, orden
            )
            if es_diagonalmente_dominante(cand_float):
                resp = input(
                    "Se encontró un reordenamiento que sí es diagonalmente "
                    "dominante. ¿Desea aplicarlo? [s/N]: "
                ).strip().lower()
                if resp in ("s", "si", "sí"):
                    matriz_frac, matriz_float = cand_frac, cand_float

    x0 = leer_vector_inicial(n)
    tol, max_iter, omega = leer_parametros()
    solucion_exacta_usuario = leer_solucion_exacta(n)

    resultado = jacobi(
        matriz_float,
        x0=x0,
        tol=tol,
        max_iter=max_iter,
        omega=omega,
        pasos_visibles=3,
        mostrar_pasos=True,
    )
    imprimir_resultados(
        resultado, matriz_frac, matriz_float, solucion_exacta_usuario
    )


if __name__ == "__main__":
    main()
