import math
import matplotlib.pyplot as plt
from edo_comun import RK4_CLASICO, resolver_edo

# Parámetros del problema
L = 4.0
T0 = 100.0
T1 = 20.0
D = (16.0 * math.log(2.0)) / (10.0 * math.pi**2)  # D ≈ 0.1123687886


def f_D(t: float, T: float) -> float:
    return (L**2 / (D * math.pi**2)) * math.log((T0 - T1) / (T - T1)) - t


def edo_temperatura(t: float, T: float) -> float:
    """dT/dt = f(D) * t"""
    return f_D(t, T) * t


def imprimir_tabla_resultados(historial: list[dict]) -> None:
    print(f"\n{'n':>5} | {'t_n':>14} | {'h_n':>14} | {'T_n':>16}")
    print("-" * 59)
    for fila in historial:
        paso = "-" if fila["h"] is None else f"{fila['h']:.8f}"
        print(f"{fila['paso']:5d} | {fila['x']:14.8f} | {paso:>14} | {fila['y']:16.10f}")


resultados_por_h = {}

# --- INCISO d) ---
for h in (0.1, 0.01):
    res = resolver_edo(
        edo_temperatura,
        x0=10.0,
        y0=60.0,
        xf=20.0,
        metodo=RK4_CLASICO,
        h=h,
        mostrar_pasos=False,
    )

    historial = res["historial"]
    resultados_por_h[h] = historial

    T_15 = next(fila["y"] for fila in historial if math.isclose(fila["x"], 15.0, abs_tol=1e-9))
    T_20 = next(fila["y"] for fila in historial if math.isclose(fila["x"], 20.0, abs_tol=1e-9))

    print(f"=== Inciso d) | h = {h} ===")
    print(f"T(15) = {T_15:.10f}")
    print(f"T(20) = {T_20:.10f}")
    imprimir_tabla_resultados(historial)
    print()

    ts = [fila["x"] for fila in historial]
    Ts = [fila["y"] for fila in historial]

    plt.figure()
    plt.plot(ts, Ts, label=f"RK4 (h = {h})")
    plt.title(f"Temperatura T(t) - RK4 con h = {h}")
    plt.xlabel("Tiempo t")
    plt.ylabel("Temperatura T(t)")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"rk4_h_{str(h).replace('.', '_')}.png", dpi=150)

plt.show()

# --- INCISO e) ---
hist_001 = resultados_por_h[0.01]
h = 0.01

T_14_99 = next(f["y"] for f in hist_001 if math.isclose(f["x"], 14.99, abs_tol=1e-9))
T_15_00 = next(f["y"] for f in hist_001 if math.isclose(f["x"], 15.00, abs_tol=1e-9))
T_15_01 = next(f["y"] for f in hist_001 if math.isclose(f["x"], 15.01, abs_tol=1e-9))

# Diferencia finita centrada de orden h^2: (T(15.01) - T(14.99)) / (2*h)
dT_dt_centrada = (T_15_01 - T_14_99) / (2.0 * h)

# Valor de referencia evaluado directamente en (#): f(D) * 15
dT_dt_edo = edo_temperatura(15.0, T_15_00)

error_abs = abs(dT_dt_centrada - dT_dt_edo)
error_rel_pct = (error_abs / abs(dT_dt_edo)) * 100.0

print("=== Inciso e) en t = 15 (h = 0.01) ===")
print(f"dT/dt (diferencia centrada O(h^2)) = {dT_dt_centrada:.10f}")
print(f"dT/dt (ecuación #)                 = {dT_dt_edo:.10f}")
print(f"Error absoluto                     = {error_abs:.10e}")
print(f"Error relativo (%)                 = {error_rel_pct:.8f} %")