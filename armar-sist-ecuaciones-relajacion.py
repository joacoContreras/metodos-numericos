import numpy as np


def normalizar_cero(valor: float, tol: float = 1e-15) -> float:
    """Evita mostrar -0.0 o residuos numéricos despreciables."""
    return 0.0 if abs(valor) < tol else float(valor)


def formatear_matriz_ampliada(matriz: np.ndarray, decimales: int = 4) -> str:
    """Formatea la matriz ampliada [A | b] con columnas alineadas."""
    n_filas, n_cols = matriz.shape
    textos = [
        [f"{normalizar_cero(matriz[i, j]):.{decimales}f}" for j in range(n_cols)]
        for i in range(n_filas)
    ]
    anchos = [
        max(len(textos[i][j]) for i in range(n_filas))
        for j in range(n_cols)
    ]

    lineas = []
    for fila in textos:
        izq = "  ".join(fila[j].rjust(anchos[j]) for j in range(n_cols - 1))
        der = fila[-1].rjust(anchos[-1])
        lineas.append(f"[ {izq} | {der} ]")
    return "\n".join(lineas)


def formatear_vector(vec: np.ndarray, decimales: int = 6) -> str:
    """Formatea un vector numérico de forma compacta."""
    return "[" + ", ".join(f"{normalizar_cero(v):.{decimales}f}" for v in vec) + "]"


def es_diagonalmente_dominante(A: np.ndarray) -> bool:
    """Verifica si A es estrictamente diagonalmente dominante por filas."""
    n = A.shape[0]
    for i in range(n):
        diag = abs(A[i, i])
        suma_otros = np.sum(np.abs(A[i, :])) - diag
        if diag <= suma_otros:
            return False
    return True


def eliminacion_gaussiana_paso_a_paso(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-12,
    mostrar_pasos: bool = True,
) -> np.ndarray:
    """Resuelve A*x = b por Eliminación Gaussiana mostrando el paso a paso."""
    n = A.shape[0]
    M = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    if mostrar_pasos:
        print("=" * 70)
        print("MÉTODO 1: ELIMINACIÓN GAUSSIANA (PASO A PASO)")
        print("=" * 70)
        print("\nMatriz ampliada inicial [A | b]:")
        print(formatear_matriz_ampliada(M))
        print("\n--- Fase 1: Eliminación hacia adelante ---")

    paso = 0
    for k in range(n - 1):
        if abs(M[k, k]) <= tol:
            fila_pivote = k + int(np.argmax(np.abs(M[k:, k])))
            if abs(M[fila_pivote, k]) <= tol:
                raise ValueError(
                    f"El sistema es singular: no hay pivote no nulo en la columna {k + 1}."
                )
            M[[k, fila_pivote]] = M[[fila_pivote, k]]
            if mostrar_pasos:
                print(
                    f"\nEtapa {k + 1} - Intercambio de filas por pivote nulo: "
                    f"F{k + 1} <-> F{fila_pivote + 1}"
                )
                print(formatear_matriz_ampliada(M))

        hubo_operacion = False
        for i in range(k + 1, n):
            if abs(M[i, k]) <= tol:
                continue

            if not hubo_operacion and mostrar_pasos:
                print(f"\nEtapa {k + 1} (pivote en F{k + 1}, col {k + 1} = {M[k, k]:.6g}):")
            hubo_operacion = True
            paso += 1

            factor = M[i, k] / M[k, k]
            if mostrar_pasos:
                print(
                    f"  Paso {paso}: F{i + 1} <- F{i + 1} - ({factor:.6g}) * F{k + 1}"
                )

            M[i, k] = 0.0
            M[i, k + 1:] = M[i, k + 1:] - factor * M[k, k + 1:]
            for j in range(k + 1, n + 1):
                M[i, j] = normalizar_cero(M[i, j])

            if mostrar_pasos:
                print(formatear_matriz_ampliada(M))

    for i in range(n):
        if abs(M[i, i]) <= tol:
            raise ValueError("El sistema no tiene solución única (pivote nulo en diagonal).")

    if mostrar_pasos:
        print("\n--- Fase 2: Sustitución hacia atrás ---")

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        terminos = [
            f"({M[i, j]:.4g})*({x[j]:.6f})"
            for j in range(i + 1, n)
            if abs(M[i, j]) > 1e-15
        ]
        suma = float(np.dot(M[i, i + 1:n], x[i + 1:n]))
        x[i] = normalizar_cero((M[i, n] - suma) / M[i, i])

        if mostrar_pasos:
            if terminos:
                numerador = f"{M[i, n]:.4g} - [{' + '.join(terminos)}]"
            else:
                numerador = f"{M[i, n]:.4g}"
            print(
                f"  x_{i + 1} = ({numerador}) / ({M[i, i]:.4g}) = {x[i]:.8f}"
            )

    if mostrar_pasos:
        print(f"\nSolución por Eliminación Gaussiana x_D = {formatear_vector(x, 8)}")

    return x


def gauss_seidel_paso_a_paso(
    A: np.ndarray,
    b: np.ndarray,
    w: float = 1.0,
    iters: int = 20,
    x0: np.ndarray | None = None,
    tol: float = 1e-12,
    mostrar_pasos: bool = True,
) -> tuple[np.ndarray, list[dict]]:
    """Resuelve A*x = b por Gauss-Seidel (o SOR si w != 1) mostrando el paso a paso."""
    n = A.shape[0]
    for i in range(n):
        if abs(A[i, i]) <= tol:
            raise ValueError(
                f"Elemento diagonal A[{i + 1}, {i + 1}] es nulo; no se puede aplicar Gauss-Seidel."
            )

    usar_relajacion = abs(w - 1.0) > 1e-12
    x = np.zeros(n, dtype=float) if x0 is None else x0.astype(float).copy()
    historial: list[dict] = []

    if mostrar_pasos:
        print("\n" + "=" * 70)
        nombre_metodo = (
            f"GAUSS-SEIDEL CON SOBRERRELAJACIÓN / SOR (w = {w})"
            if usar_relajacion
            else "GAUSS-SEIDEL CLÁSICO (w = 1.0)"
        )
        print(f"MÉTODO 2: {nombre_metodo} (PASO A PASO)")
        print("=" * 70)
        if es_diagonalmente_dominante(A):
            print("Propiedad: A es estrictamente diagonalmente dominante.")
        else:
            print("Aviso: A NO es estrictamente diagonalmente dominante.")
        print(f"Vector inicial x^(0) = {formatear_vector(x)}")

    for k in range(1, iters + 1):
        x_prev = x.copy()
        if mostrar_pasos:
            print(f"\n--- Iteración {k} ---")

        for i in range(n):
            terminos = []
            for j in range(n):
                if j != i and abs(A[i, j]) > 1e-15:
                    terminos.append(f"({A[i, j]:.4g})*({x[j]:.6f})")

            suma = float(np.dot(A[i, :i], x[:i]) + np.dot(A[i, i + 1:], x[i + 1:]))
            x_gs = (b[i] - suma) / A[i, i]

            if usar_relajacion:
                x_nuevo = (1.0 - w) * x_prev[i] + w * x_gs
            else:
                x_nuevo = x_gs

            x[i] = normalizar_cero(x_nuevo)

            if mostrar_pasos:
                numerador = (
                    f"{b[i]:.4g} - [{' + '.join(terminos)}]"
                    if terminos
                    else f"{b[i]:.4g}"
                )
                if usar_relajacion:
                    print(
                        f"  x_{i + 1}^({k}) [GS]  = ({numerador}) / ({A[i, i]:.4g}) "
                        f"= {x_gs:.8f}"
                    )
                    print(
                        f"  x_{i + 1}^({k}) [SOR] = (1 - {w:g})*({x_prev[i]:.8f}) "
                        f"+ {w:g}*({x_gs:.8f}) = {x[i]:.8f}"
                    )
                else:
                    print(
                        f"  x_{i + 1}^({k}) = ({numerador}) / ({A[i, i]:.4g}) "
                        f"= {x[i]:.8f}"
                    )

        diff = np.abs(x - x_prev)
        err_iter_inf = float(np.max(diff))
        err_iter_l1 = float(np.sum(diff))
        norm_x_l1 = float(np.sum(np.abs(x)))
        err_iter_rel = (err_iter_l1 / norm_x_l1) if norm_x_l1 > 0.0 else None

        historial.append(
            {
                "iteracion": k,
                "err_iter_inf": err_iter_inf,
                "err_iter_l1": err_iter_l1,
                "err_iter_rel": err_iter_rel,
            }
        )

        if mostrar_pasos:
            print(f"  x^({k}) = {formatear_vector(x)}")
            if err_iter_rel is not None:
                print(
                    f"  Error iterativo: max|x^({k}) - x^({k - 1})| = {err_iter_inf:.6e} | "
                    f"sum|Δx|/sum|x^({k})| = {err_iter_l1:.6e}/{norm_x_l1:.6e} "
                    f"= {err_iter_rel:.6e} ({err_iter_rel * 100:.4f}%)"
                )
            else:
                print(
                    f"  Error iterativo: max|x^({k}) - x^({k - 1})| = {err_iter_inf:.6e} | "
                    f"sum|Δx|/sum|x^({k})| = Indefinido"
                )

    return x, historial


def imprimir_calculos_error(
    A: np.ndarray,
    b: np.ndarray,
    x_D: np.ndarray,
    x_G: np.ndarray,
    w: float,
) -> None:
    """Muestra la comparación por variable, los cálculos de error y los residuos."""
    n = len(b)
    etiqueta_iter = "SOR" if abs(w - 1.0) > 1e-12 else "GS"

    print("\n" + "=" * 70)
    print("COMPARACIÓN Y CÁLCULOS DEL ERROR")
    print("=" * 70)

    print(
        f"{'Var':>4} | {etiqueta_iter:>14} | {'Gauss (Directo)':>15} | "
        f"{'|e| = |xG - xD|':>15} | {'e_rel = |e|/|xD|':>16} | {'e_rel (%)':>10}"
    )
    print("-" * 88)

    for i in range(n):
        xg = x_G[i]
        xd = x_D[i]
        err_abs = abs(xg - xd)
        if abs(xd) > 1e-15:
            err_rel = err_abs / abs(xd)
            rel_txt = f"{err_rel:16.8e}"
            pct_txt = f"{err_rel * 100:9.4f}%"
        elif err_abs == 0.0:
            rel_txt = f"{0.0:16.8e}"
            pct_txt = f"{0.0:9.4f}%"
        else:
            rel_txt = f"{'Indefinido':>16}"
            pct_txt = f"{'N/A':>10}"

        print(
            f"x_{i + 1:<2} | {xg:14.8f} | {xd:15.8f} | "
            f"{err_abs:15.8f} | {rel_txt} | {pct_txt}"
        )

    diff = np.abs(x_G - x_D)
    sum_diff = float(np.sum(diff))
    sum_xg = float(np.sum(np.abs(x_G)))
    sum_xd = float(np.sum(np.abs(x_D)))
    err_inf = float(np.max(diff))
    err_l2 = float(np.linalg.norm(x_G - x_D))
    norm_xd_l2 = float(np.linalg.norm(x_D))

    print("\n--- Desarrollo de errores globales ---")
    print(f"Error absoluto máximo (norma inf): max|x_G - x_D| = {err_inf:.8e}")
    print(f"Error absoluto norma L2:           ||x_G - x_D||_2 = {err_l2:.8e}")
    if norm_xd_l2 > 0.0:
        err_rel_l2 = err_l2 / norm_xd_l2
        print(
            f"Error relativo norma L2:           ||x_G - x_D||_2 / ||x_D||_2 = "
            f"{err_l2:.8e} / {norm_xd_l2:.8e} = {err_rel_l2:.8e} ({err_rel_l2 * 100:.4f}%)"
        )

    if sum_xg > 0.0:
        err = sum_diff / sum_xg
        print(
            "\nError relativo L1 respecto a x_G (fórmula del script):\n"
            f"  sum(|x_G - x_D|) = {sum_diff:.8e}\n"
            f"  sum(|x_G|)       = {sum_xg:.8e}\n"
            f"  err = sum(|x_G - x_D|) / sum(|x_G|) = "
            f"{sum_diff:.8e} / {sum_xg:.8e} = {err:.8e} ({err * 100:.4f}%)"
        )
    else:
        print("\nError relativo L1 respecto a x_G: Indefinido (sum(|x_G|) = 0).")

    if sum_xd > 0.0:
        err_xd = sum_diff / sum_xd
        print(
            "\nError relativo L1 respecto a x_D (referencia exacta/directa):\n"
            f"  err_ref = sum(|x_G - x_D|) / sum(|x_D|) = "
            f"{sum_diff:.8e} / {sum_xd:.8e} = {err_xd:.8e} ({err_xd * 100:.4f}%)"
        )

    res_D = float(np.max(np.abs(A @ x_D - b)))
    res_G = float(np.max(np.abs(A @ x_G - b)))
    print("\n--- Verificación de residuos ||A*x - b||_inf ---")
    print(f"  Residuo Eliminación Gaussiana: {res_D:.8e}")
    print(f"  Residuo {etiqueta_iter}:                   {res_G:.8e}")


def main() -> None:
    # ============================================================
    # CONFIGURACIÓN: elegir matriz explícita o armado con bucle for
    # ============================================================
    USAR_MATRIZ_EXPLICITA = False  # Cambiar a True para ingresar A y b explícitamente
    MOSTRAR_PASO_A_PASO = True

    w = 1.75       # Factor de relajación (usar w = 1.0 para Gauss-Seidel sin relajación)
    iters = 20     # Cantidad de iteraciones para Gauss-Seidel / SOR
    tol = 1e-12

    if USAR_MATRIZ_EXPLICITA:
        # Matriz A y vector b definidos explícitamente en el código
        A = np.array(
            [
                [4.0, -1.0, 0.0],
                [-1.0, 4.0, -1.0],
                [0.0, -1.0, 4.0],
            ],
            dtype=float,
        )
        b = np.array([15.0, 10.0, 10.0], dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or b.ndim != 1 or A.shape[0] != b.shape[0]:
            raise ValueError("Las dimensiones de A (n x n) y b (n) no coinciden.")
        n = b.shape[0]
    else:
        # Armado de A y b con bucle for (sistema tridiagonal original)
        n = 15
        A = np.zeros((n, n), dtype=float)
        b = np.ones(n, dtype=float)

        A[0, 0] = 1.0
        for i in range(1, n - 1):
            A[i, i - 1] = 1.0
            A[i, i] = -2.0
            A[i, i + 1] = 1.0
        A[n - 1, n - 1] = 1.0

    x0 = np.zeros(n, dtype=float)

    # 1. Solución directa paso a paso (Eliminación Gaussiana)
    x_D = eliminacion_gaussiana_paso_a_paso(
        A, b, tol=tol, mostrar_pasos=MOSTRAR_PASO_A_PASO
    )

    # 2. Solución iterativa paso a paso (Gauss-Seidel / SOR)
    x_G, _ = gauss_seidel_paso_a_paso(
        A, b, w=w, iters=iters, x0=x0, tol=tol, mostrar_pasos=MOSTRAR_PASO_A_PASO
    )

    # 3. Comparación y cálculos del error
    imprimir_calculos_error(A, b, x_D, x_G, w)


if __name__ == "__main__":
    main()
