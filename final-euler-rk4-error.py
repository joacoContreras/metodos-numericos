def f(t: float, y: float) -> float:
    """dy/dt = y * (4*y - t^2)"""
    return y * (4.0 * y - t**2)


def euler(t0: float, y0: float, tf: float, h: float) -> dict[float, float]:
    n_pasos = round((tf - t0) / h)
    t = t0
    y = y0
    resultados = {round(t, 6): y}

    for _ in range(n_pasos):
        y = y + h * f(t, y)
        t = t + h
        resultados[round(t, 6)] = y

    return resultados


def rk4(t0: float, y0: float, tf: float, h: float) -> dict[float, float]:
    n_pasos = round((tf - t0) / h)
    t = t0
    y = y0
    resultados = {round(t, 6): y}

    for _ in range(n_pasos):
        k1 = f(t, y)
        k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(t + h, y + h * k3)

        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = t + h
        resultados[round(t, 6)] = y

    return resultados


if __name__ == "__main__":
    t0 = 0.0
    y0 = 1.0
    tf = 3.0
    h = 0.1

    sol_euler = euler(t0, y0, tf, h)
    sol_rk4 = rk4(t0, y0, tf, h)

    instantes = [1.0, 2.0, 3.0]

    print(f"{'t':>4} | {'y_Euler':>16} | {'y_RK4':>16} | {'e_rel':>16}")
    print("-" * 62)
    for t_eval in instantes:
        clave = round(t_eval, 6)
        y_e = sol_euler[clave]
        y_r = sol_rk4[clave]
        e_rel = (y_e - y_r) / y_r
        print(f"{t_eval:4.0f} | {y_e:16.8f} | {y_r:16.8f} | {e_rel:16.8f}")