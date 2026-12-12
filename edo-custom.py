import math
from typing import Callable


def f(x: float, y: float) -> float:
    """EDO: dy/dx = (x * e^(x^2)) / y"""
    return (x * math.exp(x**2)) / y


def y_exacta(x: float) -> float:
    """Solución analítica exacta: y(x) = sqrt(e^(x^2)) = e^(x^2 / 2)"""
    return math.exp(0.5 * x**2)


def paso_euler(f: Callable, x: float, y: float, h: float) -> float:
    """Método de un paso (Euler) para calcular y_1."""
    return y + h * f(x, y)


def resolver_multipaso(
    f: Callable[[float, float], float],
    x0: float,
    y0: float,
    xf: float,
    h: float,
    metodo_arranque: Callable = paso_euler,
) -> tuple[list[float], list[float]]:
    """
    Resuelve y' = f(x, y) permitiendo personalizar fácilmente qué ocurre
    en cada índice i (i = 0, i = 1, e i >= 2).
    """
    n = round((xf - x0) / h)
    xs = [0.0] * (n + 1)
    ys = [0.0] * (n + 1)

    for k in range(n + 1):
        xs[k] = round(x0 + k * h, 10)

        if k == 0:
            # --- CONDICIÓN PARA i = 0 (dato inicial) ---
            ys[0] = y0

        elif k == 1:
            # --- CONDICIÓN PARA i = 1 (arranque de un paso: Euler) ---
            ys[1] = metodo_arranque(f, xs[0], ys[0], h)

        else:
            # --- CONDICIÓN PARA k = i + 1 >= 2 (fórmula multipaso) ---
            i = k - 1
            f_actual = f(xs[i], ys[i])
            f_anterior = f(xs[i - 1], ys[i - 1])
            ys[k] = ys[i] + h * (2.0 * f_actual - f_anterior)

    return xs, ys


if __name__ == "__main__":
    x0, y0 = 0.0, 1.0
    xf = 1.0
    h = 0.1

    xs, ys = resolver_multipaso(f, x0, y0, xf, h)

    print(f"{'i':>3} | {'x_i':>6} | {'y_aprox':>14} | {'y_exacta':>14} | {'Error abs':>14}")
    print("-" * 62)
    for i, (x_val, y_ap) in enumerate(zip(xs, ys)):
        y_ex = y_exacta(x_val)
        err = abs(y_ex - y_ap)
        print(f"{i:3d} | {x_val:6.2f} | {y_ap:14.8f} | {y_ex:14.8f} | {err:14.8e}")