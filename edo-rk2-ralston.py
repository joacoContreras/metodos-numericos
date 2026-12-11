import math


def f1(t, u1, u2):
    """u1' = y' = u2"""
    return u2


def f2(t, u1, u2):
    """u2' = y'' = 2*cos(1.5*t) - 0.8*u2 - 4*u1"""
    return 2.0 * math.cos(1.5 * t) - 0.8 * u2 - 4.0 * u1


def ralston_sistema(t0, u1_0, u2_0, t_final, h):
    """Integra un sistema de 2 EDOs de primer orden usando Ralston (RK2)."""
    t = t0
    u1 = u1_0
    u2 = u2_0

    n_pasos = round((t_final - t0) / h)

    for _ in range(n_pasos):
        # Etapa 1: pendientes en (t, u1, u2)
        k1_1 = f1(t, u1, u2)
        k1_2 = f2(t, u1, u2)

        # Etapa 2: pendientes en (t + 2h/3, u1 + 2h/3 * k1_1, u2 + 2h/3 * k1_2)
        t_medio = t + (2.0 / 3.0) * h
        u1_medio = u1 + (2.0 / 3.0) * h * k1_1
        u2_medio = u2 + (2.0 / 3.0) * h * k1_2

        k2_1 = f1(t_medio, u1_medio, u2_medio)
        k2_2 = f2(t_medio, u1_medio, u2_medio)

        # Actualización del estado
        u1 = u1 + (h / 4.0) * (k1_1 + 3.0 * k2_1)
        u2 = u2 + (h / 4.0) * (k1_2 + 3.0 * k2_2)
        t = t + h

    return t, u1, u2


if __name__ == "__main__":
    t0 = 0.0
    y0 = 0.0
    yp0 = 0.0
    t_final = 2.0
    h = 0.01

    t_fin, y_2, yp_2 = ralston_sistema(t0, y0, yp0, t_final, h)

    print(f"Tiempo final alcanzado: {t_fin:.6f}")
    print(f"y(2)  = {y_2:.10f}")
    print(f"y'(2) = {yp_2:.10f}")