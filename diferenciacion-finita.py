"""Diferenciación numérica de segundo orden e integración en tablas discretas.

Ejecutar con python3 diferenciacion-finita.py.
"""

from __future__ import annotations

import math
from typing import Sequence

from integracion_comun import equiespaciados
from numericos_comun import (
    elegir,
    evaluar_real,
    formato,
    leer_entero,
    leer_expresion,
    leer_numero,
    limites,
    malla,
    numero,
)

METODOS_INTEGRACION = {
    "1": "trapecio",
    "2": "simpson_1_3",
    "3": "simpson_3_8",
    "4": "comparar",
}


def imprimir_tabla(
    titulo: str,
    encabezados: Sequence[str],
    filas: Sequence[Sequence[str]],
    alineaciones: Sequence[str] | None = None,
) -> None:
    """Imprime una tabla alineada con bordes ASCII y anchos dinámicos."""
    if alineaciones is None:
        alineaciones = ["<"] * len(encabezados)
    anchos = [
        max(len(str(enc)), *(len(str(fila[col])) for fila in filas)) if filas else len(str(enc))
        for col, enc in enumerate(encabezados)
    ]
    separador = "+-" + "-+-".join("-" * ancho for ancho in anchos) + "-+"

    def formatear_fila(celdas: Sequence[str]) -> str:
        partes = [
            f"{str(celda):>{ancho}}" if al == ">" else f"{str(celda):<{ancho}}"
            for celda, ancho, al in zip(celdas, anchos, alineaciones)
        ]
        return "| " + " | ".join(partes) + " |"

    print(f"\n=== {titulo} ===")
    print(separador)
    print(formatear_fila(encabezados))
    print(separador)
    for fila in filas:
        print(formatear_fila(fila))
    print(separador)


def detalle_derivada_cuadratica_3_puntos(
    xa: float,
    fa: float,
    xb: float,
    fb: float,
    xc: float,
    fc: float,
    xi: float,
) -> dict:
    """Calcula la derivada del interpolante cuadrático de Lagrange en xi con todos sus pasos."""
    xa, fa = numero(xa, "xa"), numero(fa, "fa")
    xb, fb = numero(xb, "xb"), numero(fb, "fb")
    xc, fc = numero(xc, "xc"), numero(fc, "fc")
    xi = numero(xi, "xi")

    if len({xa, xb, xc}) < 3:
        raise ValueError("Se requieren tres abscisas distintas para la fórmula cuadrática.")

    def peso_lagrange(xk: float, otro1: float, otro2: float) -> dict:
        num = 2.0 * xi - otro1 - otro2
        d1 = xk - otro1
        d2 = xk - otro2
        den = d1 * d2
        peso = numero(num / den, "Peso de Lagrange")
        return {
            "xk": xk,
            "otro1": otro1,
            "otro2": otro2,
            "num": num,
            "d1": d1,
            "d2": d2,
            "den": den,
            "peso": peso,
        }

    pa = peso_lagrange(xa, xb, xc)
    pb = peso_lagrange(xb, xa, xc)
    pc = peso_lagrange(xc, xa, xb)

    term_a = numero(fa * pa["peso"], "Aporte a")
    term_b = numero(fb * pb["peso"], "Aporte b")
    term_c = numero(fc * pc["peso"], "Aporte c")

    derivada = numero(math.fsum([term_a, term_b, term_c]), "Derivada aproximada")
    expr = (
        f"({formato(pa['peso'])})*f({formato(xa)}) + "
        f"({formato(pb['peso'])})*f({formato(xb)}) + "
        f"({formato(pc['peso'])})*f({formato(xc)})"
    )
    return {
        "xa": xa, "fa": fa,
        "xb": xb, "fb": fb,
        "xc": xc, "fc": fc,
        "xi": xi,
        "pesos": (pa, pb, pc),
        "aportes": (term_a, term_b, term_c),
        "derivada": derivada,
        "expresion": expr,
    }


def derivada_cuadratica_3_puntos(
    xa: float,
    fa: float,
    xb: float,
    fb: float,
    xc: float,
    fc: float,
    xi: float,
) -> tuple[float, str]:
    """Evalúa la derivada del polinomio interpolante cuadrático en xi.

    Devuelve (valor_derivada, expresion_formateada).
    """
    detalle = detalle_derivada_cuadratica_3_puntos(xa, fa, xb, fb, xc, fc, xi)
    return detalle["derivada"], detalle["expresion"]


def derivadas_segundo_orden_tabla(
    xs: Sequence[float], fs: Sequence[float]
) -> list[dict]:
    """Calcula f'(x_i) de segundo orden para una tabla (equiespaciada o no)."""
    if len(xs) != len(fs) or len(xs) < 3:
        raise ValueError("Se requieren al menos 3 puntos (x, f(x)) con igual longitud.")

    x_vals = [numero(x, "x") for x in xs]
    f_vals = [numero(f, "f(x)") for f in fs]

    if any(x_vals[i] >= x_vals[i + 1] for i in range(len(x_vals) - 1)):
        raise ValueError("Los valores de x deben estar estrictamente crecientes.")

    n = len(x_vals)
    resultados = []

    for i in range(n):
        if i == 0:
            a, b, c = 0, 1, 2
            tipo = "adelante"
        elif i == n - 1:
            a, b, c = n - 3, n - 2, n - 1
            tipo = "atras"
        else:
            a, b, c = i - 1, i, i + 1
            tipo = "centrado"

        h_izq = x_vals[b] - x_vals[a]
        h_der = x_vals[c] - x_vals[b]
        uniforme = equiespaciados([x_vals[a], x_vals[b], x_vals[c]])

        if tipo == "adelante":
            esquema = (
                "Hacia adelante (2.º orden)"
                if uniforme
                else "Hacia adelante no uniforme (2.º orden)"
            )
        elif tipo == "atras":
            esquema = (
                "Hacia atrás (2.º orden)"
                if uniforme
                else "Hacia atrás no uniforme (2.º orden)"
            )
        else:
            esquema = (
                "Centrado uniforme (2.º orden)"
                if uniforme
                else "Centrado no uniforme (2.º orden)"
            )

        detalle = detalle_derivada_cuadratica_3_puntos(
            x_vals[a], f_vals[a],
            x_vals[b], f_vals[b],
            x_vals[c], f_vals[c],
            x_vals[i],
        )
        resultados.append(
            {
                "indice": i,
                "x": x_vals[i],
                "f": f_vals[i],
                "df": detalle["derivada"],
                "tipo": tipo,
                "esquema": esquema,
                "expresion": detalle["expresion"],
                "nodos_indices": (a, b, c),
                "h_izq": h_izq,
                "h_der": h_der,
                "uniforme": uniforme,
                "detalle": detalle,
            }
        )

    return resultados


def mostrar_pasos_derivadas(filas: Sequence[dict]) -> None:
    """Muestra el desarrollo paso a paso exacto de todas las derivadas calculadas."""
    print("\n=== PASO A PASO: DIFERENCIACIÓN NUMÉRICA (2.º ORDEN) ===")
    print("Polinomio interpolante cuadrático de Lagrange en 3 nodos (xa, xb, xc):")
    print("  P_2'(x_i) = f(xa)·La'(x_i) + f(xb)·Lb'(x_i) + f(xc)·Lc'(x_i)")
    print("  La'(x_i) = (2·x_i - xb - xc) / [(xa - xb)·(xa - xc)]")
    print("  Lb'(x_i) = (2·x_i - xa - xc) / [(xb - xa)·(xb - xc)]")
    print("  Lc'(x_i) = (2·x_i - xa - xb) / [(xc - xa)·(xc - xb)]")

    etiquetas = ("La'", "Lb'", "Lc'")
    for fila in filas:
        i = fila["indice"]
        det = fila["detalle"]
        a, b, c = fila["nodos_indices"]
        print(f"\n--- Punto i = {i}: x_{i} = {formato(fila['x'])}, f(x_{i}) = {formato(fila['f'])} ---")
        print(f"  Esquema: {fila['esquema']}")
        print(
            f"  Nodos elegidos: (x_{a}={formato(det['xa'])}, f={formato(det['fa'])}), "
            f"(x_{b}={formato(det['xb'])}, f={formato(det['fb'])}), "
            f"(x_{c}={formato(det['xc'])}, f={formato(det['fc'])})"
        )
        if fila["uniforme"]:
            h = fila["h_izq"]
            print(
                f"  Espaciamiento: h_1 = {formato(fila['h_izq'])}, "
                f"h_2 = {formato(fila['h_der'])} (uniforme, h = {formato(h)})"
            )
            if fila["tipo"] == "adelante":
                num_df = -3.0 * det["fa"] + 4.0 * det["fb"] - det["fc"]
                print(
                    f"  Fórmula equivalente: (-3·f(x_{a}) + 4·f(x_{b}) - f(x_{c})) / (2·h) = "
                    f"(-3·({formato(det['fa'])}) + 4·({formato(det['fb'])}) - ({formato(det['fc'])})) / (2·{formato(h)}) = "
                    f"{formato(num_df)} / {formato(2.0 * h)} = {formato(fila['df'])}"
                )
            elif fila["tipo"] == "atras":
                num_df = det["fa"] - 4.0 * det["fb"] + 3.0 * det["fc"]
                print(
                    f"  Fórmula equivalente: (f(x_{a}) - 4·f(x_{b}) + 3·f(x_{c})) / (2·h) = "
                    f"(({formato(det['fa'])}) - 4·({formato(det['fb'])}) + 3·({formato(det['fc'])})) / (2·{formato(h)}) = "
                    f"{formato(num_df)} / {formato(2.0 * h)} = {formato(fila['df'])}"
                )
            else:
                num_df = det["fc"] - det["fa"]
                print(
                    f"  Fórmula equivalente: (f(x_{c}) - f(x_{a})) / (2·h) = "
                    f"({formato(det['fc'])} - ({formato(det['fa'])})) / (2·{formato(h)}) = "
                    f"{formato(num_df)} / {formato(2.0 * h)} = {formato(fila['df'])}"
                )
        else:
            print(
                f"  Espaciamiento no uniforme: h_izq = {formato(fila['h_izq'])}, "
                f"h_der = {formato(fila['h_der'])}"
            )

        print(f"  Cálculo de pesos en x_i = {formato(det['xi'])}:")
        for nombre, p in zip(etiquetas, det["pesos"]):
            print(
                f"    {nombre}({formato(det['xi'])}) = "
                f"(2·({formato(det['xi'])}) - ({formato(p['otro1'])}) - ({formato(p['otro2'])})) / "
                f"[({formato(p['xk'])} - ({formato(p['otro1'])}))·({formato(p['xk'])} - ({formato(p['otro2'])}))]"
            )
            print(
                f"               = {formato(p['num'])} / "
                f"[({formato(p['d1'])})·({formato(p['d2'])})] = "
                f"{formato(p['num'])} / {formato(p['den'])} = {formato(p['peso'])}"
            )

        suma_pesos = math.fsum(p["peso"] for p in det["pesos"])
        nota_cero = " (≈ 0)" if 0 < abs(suma_pesos) < 1e-12 else ""
        print(
            "    Control de pesos: "
            + " + ".join(f"({formato(p['peso'])})" for p in det["pesos"])
            + f" = {formato(suma_pesos)}{nota_cero}"
        )

        f_vals = (det["fa"], det["fb"], det["fc"])
        terminos_sust = " + ".join(
            f"({formato(fv)})·({formato(p['peso'])})"
            for fv, p in zip(f_vals, det["pesos"])
        )
        aportes_str = " + ".join(f"({formato(ap)})" for ap in det["aportes"])
        print(f"  Combinación lineal:")
        print(f"    f'({formato(det['xi'])}) ≈ {terminos_sust}")
        print(f"               = {aportes_str}")
        print(f"               = {formato(det['derivada'])}")


def mostrar_tabla_resultados(
    filas: Sequence[dict], gs: Sequence[float] | None = None
) -> None:
    """Arma e imprime los resultados de diferenciación (e integrando opcional) en tabla."""
    if gs is None:
        encabezados = ["i", "x_i", "f(x_i)", "f'(x_i)", "Esquema"]
        alineaciones = [">", ">", ">", ">", "<"]
        cuerpo = [
            [
                str(f["indice"]),
                formato(f["x"]),
                formato(f["f"]),
                formato(f["df"]),
                f["esquema"],
            ]
            for f in filas
        ]
    else:
        encabezados = ["i", "x_i", "f(x_i)", "f'(x_i)", "g(x_i)=x·f'(x)", "Esquema"]
        alineaciones = [">", ">", ">", ">", ">", "<"]
        cuerpo = [
            [
                str(f["indice"]),
                formato(f["x"]),
                formato(f["f"]),
                formato(f["df"]),
                formato(g),
                f["esquema"],
            ]
            for f, g in zip(filas, gs)
        ]
    imprimir_tabla("TABLA DE RESULTADOS", encabezados, cuerpo, alineaciones)


def calcular_integrando_xfp(
    filas: Sequence[dict], *, mostrar_pasos: bool = True
) -> list[float]:
    """Calcula g(x_i) = x_i * f'(x_i) mostrando cada producto paso a paso."""
    gs = []
    if mostrar_pasos:
        print("\n=== PASO A PASO: CÁLCULO DEL INTEGRANDO g(x_i) = x_i · f'(x_i) ===")
    for f in filas:
        g = numero(f["x"] * f["df"], "g(x)")
        gs.append(g)
        if mostrar_pasos:
            print(
                f"  g(x_{f['indice']}) = x_{f['indice']} · f'(x_{f['indice']}) = "
                f"({formato(f['x'])}) · ({formato(f['df'])}) = {formato(g)}"
            )
    return gs


def _validar_xy_integracion(
    xs: Sequence[float], ys: Sequence[float], minimo: int = 2
) -> tuple[list[float], list[float]]:
    if len(xs) != len(ys) or len(xs) < minimo:
        raise ValueError(f"Se requieren al menos {minimo} puntos para integrar.")
    x_vals = [numero(x, "x") for x in xs]
    y_vals = [numero(y, "y") for y in ys]
    if any(x_vals[i] >= x_vals[i + 1] for i in range(len(x_vals) - 1)):
        raise ValueError("Los valores de x deben estar estrictamente crecientes.")
    return x_vals, y_vals


def _pesos_cubicos_desiguales(
    x0: float, x1: float, x2: float, x3: float
) -> tuple[tuple[float, float, float, float], list[dict]]:
    """Pesos exactos de la integral del interpolante cúbico de Lagrange en [x0, x3]."""
    u = [0.0, x1 - x0, x2 - x0, x3 - x0]
    L = u[3]
    pesos = []
    detalles = []
    for k in range(4):
        otros = [u[j] for j in range(4) if j != k]
        s1, s2, s3 = otros
        c2 = -(s1 + s2 + s3)
        c1 = s1 * s2 + s1 * s3 + s2 * s3
        c0 = -s1 * s2 * s3
        num = (L**4) / 4.0 + c2 * (L**3) / 3.0 + c1 * (L**2) / 2.0 + c0 * L
        den = (u[k] - s1) * (u[k] - s2) * (u[k] - s3)
        peso = numero(num / den, "Peso cúbico")
        pesos.append(peso)
        detalles.append(
            {
                "k": k,
                "uk": u[k],
                "otros": (s1, s2, s3),
                "c2": c2,
                "c1": c1,
                "c0": c0,
                "num": num,
                "den": den,
                "peso": peso,
            }
        )
    return tuple(pesos), detalles  # type: ignore[return-value]


def _paso_trapecio(
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    i: int,
    *,
    etiqueta: str = "T",
    mostrar_pasos: bool = True,
) -> dict:
    x0, x1 = x_vals[i], x_vals[i + 1]
    y0, y1 = y_vals[i], y_vals[i + 1]
    h = x1 - x0
    semih = h / 2.0
    suma_y = y0 + y1
    aporte = numero(semih * suma_y, "Aporte del trapecio")
    if mostrar_pasos:
        print(f"\n  {etiqueta}_{i} (nodos {i}..{i + 1}, intervalo [{formato(x0)}, {formato(x1)}]):")
        print(f"    h_{i} = {formato(x1)} - ({formato(x0)}) = {formato(h)}")
        print(f"    y_{i} + y_{i + 1} = ({formato(y0)}) + ({formato(y1)}) = {formato(suma_y)}")
        print(
            f"    {etiqueta}_{i} = (h_{i}/2)·(y_{i} + y_{i + 1}) = "
            f"({formato(h)}/2)·({formato(suma_y)}) = ({formato(semih)})·({formato(suma_y)}) = {formato(aporte)}"
        )
    return {
        "nodos": f"{i}..{i + 1}",
        "intervalo": f"[{formato(x0)}, {formato(x1)}]",
        "regla": "Trapecio",
        "h": formato(h),
        "integral": aporte,
    }


def _paso_simpson_1_3(
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    i: int,
    *,
    permitir_desiguales: bool,
    mostrar_pasos: bool = True,
) -> dict:
    x0, x1, x2 = x_vals[i], x_vals[i + 1], x_vals[i + 2]
    y0, y1, y2 = y_vals[i], y_vals[i + 1], y_vals[i + 2]
    h0, h1 = x1 - x0, x2 - x1
    uniforme = equiespaciados([x0, x1, x2])

    if uniforme:
        h = (x2 - x0) / 2.0
        regla = "Simpson 1/3"
        cuatro_y1 = 4.0 * y1
        combinacion = y0 + cuatro_y1 + y2
        factor = h / 3.0
        aporte = numero(factor * combinacion, "Aporte Simpson 1/3")
        if mostrar_pasos:
            print(f"\n  Panel {i}..{i + 2} (intervalo [{formato(x0)}, {formato(x2)}]) — {regla}:")
            print(f"    h = ({formato(x2)} - ({formato(x0)})) / 2 = {formato(h)}")
            print(f"    4·g_{i + 1} = 4·({formato(y1)}) = {formato(cuatro_y1)}")
            print(
                f"    g_{i} + 4·g_{i + 1} + g_{i + 2} = "
                f"({formato(y0)}) + ({formato(cuatro_y1)}) + ({formato(y2)}) = {formato(combinacion)}"
            )
            print(
                f"    S = (h/3)·[g_{i} + 4·g_{i + 1} + g_{i + 2}] = "
                f"({formato(h)}/3)·({formato(combinacion)}) = ({formato(factor)})·({formato(combinacion)}) = {formato(aporte)}"
            )
        h_texto = formato(h)
    else:
        if not permitir_desiguales:
            raise ValueError(
                f"Simpson 1/3 exige pasos iguales en los nodos {i}..{i + 2} "
                f"(h0={formato(h0)}, h1={formato(h1)})."
            )
        regla = "Cuadrática desigual"
        L = x2 - x0
        w0 = numero((L / 6.0) * (2.0 - h1 / h0), "Peso w0")
        w1 = numero((L / 6.0) * (2.0 + h0 / h1 + h1 / h0), "Peso w1")
        w2 = numero((L / 6.0) * (2.0 - h0 / h1), "Peso w2")
        ap0 = numero(w0 * y0, "Aporte 0")
        ap1 = numero(w1 * y1, "Aporte 1")
        ap2 = numero(w2 * y2, "Aporte 2")
        aporte = numero(math.fsum([ap0, ap1, ap2]), "Aporte cuadrático desigual")
        if mostrar_pasos:
            print(f"\n  Panel {i}..{i + 2} (intervalo [{formato(x0)}, {formato(x2)}]) — {regla}:")
            print(f"    h_0 = {formato(h0)}, h_1 = {formato(h1)}, L = x_{i + 2} - x_{i} = {formato(L)}")
            print(f"    w_0 = (L/6)·(2 - h_1/h_0) = ({formato(L)}/6)·(2 - {formato(h1)}/{formato(h0)}) = {formato(w0)}")
            print(
                f"    w_1 = (L/6)·(2 + h_0/h_1 + h_1/h_0) = "
                f"({formato(L)}/6)·(2 + {formato(h0)}/{formato(h1)} + {formato(h1)}/{formato(h0)}) = {formato(w1)}"
            )
            print(f"    w_2 = (L/6)·(2 - h_0/h_1) = ({formato(L)}/6)·(2 - {formato(h0)}/{formato(h1)}) = {formato(w2)}")
            print(
                f"    S = ({formato(w0)})·({formato(y0)}) + ({formato(w1)})·({formato(y1)}) + ({formato(w2)})·({formato(y2)})"
            )
            print(f"      = ({formato(ap0)}) + ({formato(ap1)}) + ({formato(ap2)}) = {formato(aporte)}")
        h_texto = f"{formato(h0)}, {formato(h1)}"

    return {
        "nodos": f"{i}..{i + 2}",
        "intervalo": f"[{formato(x0)}, {formato(x2)}]",
        "regla": regla,
        "h": h_texto,
        "integral": aporte,
    }


def _paso_simpson_3_8(
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    i: int,
    *,
    permitir_desiguales: bool,
    mostrar_pasos: bool = True,
) -> dict:
    x0, x1, x2, x3 = x_vals[i], x_vals[i + 1], x_vals[i + 2], x_vals[i + 3]
    y0, y1, y2, y3 = y_vals[i], y_vals[i + 1], y_vals[i + 2], y_vals[i + 3]
    h0, h1, h2 = x1 - x0, x2 - x1, x3 - x2
    uniforme = equiespaciados([x0, x1, x2, x3])

    if uniforme:
        h = (x3 - x0) / 3.0
        regla = "Simpson 3/8"
        tres_y1 = 3.0 * y1
        tres_y2 = 3.0 * y2
        combinacion = y0 + tres_y1 + tres_y2 + y3
        factor = 3.0 * h / 8.0
        aporte = numero(factor * combinacion, "Aporte Simpson 3/8")
        if mostrar_pasos:
            print(f"\n  Panel {i}..{i + 3} (intervalo [{formato(x0)}, {formato(x3)}]) — {regla}:")
            print(f"    h = ({formato(x3)} - ({formato(x0)})) / 3 = {formato(h)}")
            print(f"    3·g_{i + 1} = 3·({formato(y1)}) = {formato(tres_y1)} | 3·g_{i + 2} = 3·({formato(y2)}) = {formato(tres_y2)}")
            print(
                f"    g_{i} + 3·g_{i + 1} + 3·g_{i + 2} + g_{i + 3} = "
                f"({formato(y0)}) + ({formato(tres_y1)}) + ({formato(tres_y2)}) + ({formato(y3)}) = {formato(combinacion)}"
            )
            print(
                f"    S_3/8 = (3·h/8)·[g_{i} + 3·g_{i + 1} + 3·g_{i + 2} + g_{i + 3}] = "
                f"(3·{formato(h)}/8)·({formato(combinacion)}) = ({formato(factor)})·({formato(combinacion)}) = {formato(aporte)}"
            )
        h_texto = formato(h)
    else:
        if not permitir_desiguales:
            raise ValueError(
                f"Simpson 3/8 exige pasos iguales en los nodos {i}..{i + 3} "
                f"(pasos: {formato(h0)}, {formato(h1)}, {formato(h2)})."
            )
        regla = "Cúbica desigual"
        pesos, det_pesos = _pesos_cubicos_desiguales(x0, x1, x2, x3)
        ys_panel = (y0, y1, y2, y3)
        aportes = [numero(w * y, "Aporte cúbico") for w, y in zip(pesos, ys_panel)]
        aporte = numero(math.fsum(aportes), "Aporte cúbico desigual")
        if mostrar_pasos:
            L = x3 - x0
            print(f"\n  Panel {i}..{i + 3} (intervalo [{formato(x0)}, {formato(x3)}]) — {regla}:")
            print(
                f"    Pasos: h_0={formato(h0)}, h_1={formato(h1)}, h_2={formato(h2)} | "
                f"u = x - x_{i} en [0, {formato(L)}]"
            )
            for d in det_pesos:
                print(
                    f"    w_{d['k']}: (c2={formato(d['c2'])}, c1={formato(d['c1'])}, c0={formato(d['c0'])}) "
                    f"-> int/den = {formato(d['num'])} / {formato(d['den'])} = {formato(d['peso'])}"
                )
            print(
                "    S = "
                + " + ".join(f"({formato(w)})·({formato(y)})" for w, y in zip(pesos, ys_panel))
            )
            print(
                "      = "
                + " + ".join(f"({formato(ap)})" for ap in aportes)
                + f" = {formato(aporte)}"
            )
        h_texto = f"{formato(h0)}, {formato(h1)}, {formato(h2)}"

    return {
        "nodos": f"{i}..{i + 3}",
        "intervalo": f"[{formato(x0)}, {formato(x3)}]",
        "regla": regla,
        "h": h_texto,
        "integral": aporte,
    }


def _resumir_integracion(
    nombre_metodo: str,
    tramos: list[dict],
    a: float,
    b: float,
    *,
    mostrar_pasos: bool,
) -> dict:
    total = numero(math.fsum(t["integral"] for t in tramos), "Integral total")
    if mostrar_pasos:
        print("\n  Suma de tramos:")
        print("    I ≈ " + " + ".join(f"({formato(t['integral'])})" for t in tramos) + f" = {formato(total)}")
        filas_tabla = [
            [str(idx + 1), t["nodos"], t["intervalo"], t["h"], t["regla"], formato(t["integral"])]
            for idx, t in enumerate(tramos)
        ]
        imprimir_tabla(
            f"TABLA DE INTEGRACIÓN: {nombre_metodo.upper()}",
            ["Tramo", "Nodos", "Intervalo", "Paso(s) h", "Regla aplicada", "Aporte"],
            filas_tabla,
            [">", "<", "<", ">", "<", ">"],
        )
        print(f"Resultado [{nombre_metodo}]: I = ∫_{formato(a)}^{formato(b)} x·f'(x) dx ≈ {formato(total)}")
    return {"metodo": nombre_metodo, "integral": total, "tramos": tramos}


def integrar_trapecio_compuesto(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    mostrar_pasos: bool = True,
) -> dict:
    """Integra una tabla (xs, ys) mediante regla del trapecio compuesta paso a paso."""
    x_vals, y_vals = _validar_xy_integracion(xs, ys, minimo=2)
    n = len(x_vals) - 1
    if mostrar_pasos:
        print("\n=== PASO A PASO: INTEGRACIÓN POR TRAPECIO COMPUESTO ===")
        print(f"Subintervalos: {n} | Puntos: {len(x_vals)}")
        print("Fórmula por subintervalo: T_i = (x_(i+1) - x_i) / 2 · [g(x_i) + g(x_(i+1))]")
        if equiespaciados(x_vals):
            h = (x_vals[-1] - x_vals[0]) / n
            print(f"Malla uniforme (h = {formato(h)}): T = (h/2)·[g_0 + 2·(g_1 + ... + g_{n - 1}) + g_{n}]")
        else:
            print("Malla no uniforme: se aplica h_i = x_(i+1) - x_i en cada subintervalo.")

    tramos = [
        _paso_trapecio(x_vals, y_vals, i, etiqueta="T", mostrar_pasos=mostrar_pasos)
        for i in range(n)
    ]
    return _resumir_integracion(
        "Trapecio compuesto", tramos, x_vals[0], x_vals[-1], mostrar_pasos=mostrar_pasos
    )


def trapecio_compuesto_discreto(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Integra una tabla (xs, ys) mediante regla del trapecio compuesta."""
    return integrar_trapecio_compuesto(xs, ys, mostrar_pasos=False)["integral"]


def integrar_simpson_1_3_compuesto(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    politica_impar: str = "trapecio",
    permitir_desiguales: bool = True,
    mostrar_pasos: bool = True,
) -> dict:
    """Integra una tabla (xs, ys) mediante Simpson 1/3 compuesto paso a paso."""
    x_vals, y_vals = _validar_xy_integracion(xs, ys, minimo=3)
    if politica_impar not in {"error", "trapecio", "3/8"}:
        raise ValueError("politica_impar debe ser 'error', 'trapecio' o '3/8'.")

    n = len(x_vals) - 1
    if n % 2:
        if politica_impar == "error":
            raise ValueError("Simpson 1/3 compuesto requiere una cantidad par de subintervalos.")
        if politica_impar == "3/8" and n < 3:
            raise ValueError("El cierre con Simpson 3/8 requiere al menos 3 subintervalos.")

    if mostrar_pasos:
        print("\n=== PASO A PASO: INTEGRACIÓN POR SIMPSON 1/3 COMPUESTO ===")
        print(f"Subintervalos: {n} | Puntos: {len(x_vals)}")
        print("Fórmula (pasos iguales): S = (h/3)·[g_i + 4·g_(i+1) + g_(i+2)]")
        if n % 2:
            print(f"Cantidad impar de subintervalos: cierre elegido = {politica_impar}.")

    fin_pares = n if n % 2 == 0 else n - (3 if politica_impar == "3/8" else 1)
    tramos = [
        _paso_simpson_1_3(
            x_vals,
            y_vals,
            i,
            permitir_desiguales=permitir_desiguales,
            mostrar_pasos=mostrar_pasos,
        )
        for i in range(0, fin_pares, 2)
    ]

    if n % 2:
        if politica_impar == "3/8":
            tramos.append(
                _paso_simpson_3_8(
                    x_vals,
                    y_vals,
                    fin_pares,
                    permitir_desiguales=permitir_desiguales,
                    mostrar_pasos=mostrar_pasos,
                )
            )
        else:
            tramos.append(
                _paso_trapecio(
                    x_vals,
                    y_vals,
                    fin_pares,
                    etiqueta="Cierre T",
                    mostrar_pasos=mostrar_pasos,
                )
            )

    nombre = "Simpson 1/3 compuesto"
    if n % 2:
        nombre += f" (cierre {politica_impar})"
    return _resumir_integracion(
        nombre, tramos, x_vals[0], x_vals[-1], mostrar_pasos=mostrar_pasos
    )


def integrar_simpson_3_8_compuesto(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    permitir_desiguales: bool = True,
    mostrar_pasos: bool = True,
) -> dict:
    """Integra una tabla (xs, ys) mediante Simpson 3/8 compuesto paso a paso."""
    x_vals, y_vals = _validar_xy_integracion(xs, ys, minimo=4)
    n = len(x_vals) - 1
    paneles_3_8 = n // 3
    resto = n % 3

    if mostrar_pasos:
        print("\n=== PASO A PASO: INTEGRACIÓN POR SIMPSON 3/8 COMPUESTO ===")
        print(f"Subintervalos: {n} | Puntos: {len(x_vals)}")
        print("Fórmula (pasos iguales): S_3/8 = (3·h/8)·[g_i + 3·g_(i+1) + 3·g_(i+2) + g_(i+3)]")
        if resto == 2:
            print("Resto de 2 subintervalos: se cierra con Simpson 1/3.")
        elif resto == 1:
            print("Resto de 1 subintervalo: se cierra con Trapecio.")

    tramos = []
    pos = 0
    for _ in range(paneles_3_8):
        tramos.append(
            _paso_simpson_3_8(
                x_vals,
                y_vals,
                pos,
                permitir_desiguales=permitir_desiguales,
                mostrar_pasos=mostrar_pasos,
            )
        )
        pos += 3

    if resto == 2:
        tramos.append(
            _paso_simpson_1_3(
                x_vals,
                y_vals,
                pos,
                permitir_desiguales=permitir_desiguales,
                mostrar_pasos=mostrar_pasos,
            )
        )
    elif resto == 1:
        tramos.append(
            _paso_trapecio(
                x_vals,
                y_vals,
                pos,
                etiqueta="Cierre T",
                mostrar_pasos=mostrar_pasos,
            )
        )

    nombre = "Simpson 3/8 compuesto"
    if resto == 2:
        nombre += " (cierre 1/3)"
    elif resto == 1:
        nombre += " (cierre trapecio)"
    return _resumir_integracion(
        nombre, tramos, x_vals[0], x_vals[-1], mostrar_pasos=mostrar_pasos
    )


def integrar_tabla(
    xs: Sequence[float],
    ys: Sequence[float],
    metodo: str = "trapecio",
    *,
    politica_impar: str = "trapecio",
    permitir_desiguales: bool = True,
    mostrar_pasos: bool = True,
) -> dict:
    """Despacha la integración de una tabla discreta según el método solicitado."""
    if metodo == "trapecio":
        return integrar_trapecio_compuesto(xs, ys, mostrar_pasos=mostrar_pasos)
    if metodo == "simpson_1_3":
        return integrar_simpson_1_3_compuesto(
            xs,
            ys,
            politica_impar=politica_impar,
            permitir_desiguales=permitir_desiguales,
            mostrar_pasos=mostrar_pasos,
        )
    if metodo == "simpson_3_8":
        return integrar_simpson_3_8_compuesto(
            xs,
            ys,
            permitir_desiguales=permitir_desiguales,
            mostrar_pasos=mostrar_pasos,
        )
    raise ValueError(f"Método de integración desconocido: {metodo}")


def comparar_metodos_integracion(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    politica_impar: str = "trapecio",
    permitir_desiguales: bool = True,
    mostrar_pasos: bool = True,
) -> list[dict]:
    """Ejecuta todos los métodos de integración aplicables y muestra una tabla comparativa."""
    resultados = [integrar_trapecio_compuesto(xs, ys, mostrar_pasos=mostrar_pasos)]
    if len(xs) >= 3:
        try:
            resultados.append(
                integrar_simpson_1_3_compuesto(
                    xs,
                    ys,
                    politica_impar=politica_impar,
                    permitir_desiguales=permitir_desiguales,
                    mostrar_pasos=mostrar_pasos,
                )
            )
        except ValueError as err:
            if mostrar_pasos:
                print(f"\n[Simpson 1/3 omitido]: {err}")
    if len(xs) >= 4:
        try:
            resultados.append(
                integrar_simpson_3_8_compuesto(
                    xs,
                    ys,
                    permitir_desiguales=permitir_desiguales,
                    mostrar_pasos=mostrar_pasos,
                )
            )
        except ValueError as err:
            if mostrar_pasos:
                print(f"\n[Simpson 3/8 omitido]: {err}")

    if mostrar_pasos and len(resultados) > 1:
        ref = resultados[0]["integral"]
        filas_comp = [
            [
                r["metodo"],
                str(len(r["tramos"])),
                formato(r["integral"]),
                formato(abs(r["integral"] - ref)),
            ]
            for r in resultados
        ]
        imprimir_tabla(
            "COMPARACIÓN DE MÉTODOS DE INTEGRACIÓN",
            ["Método", "Tramos", "Integral aproximada", "|Dif. vs Trapecio|"],
            filas_comp,
            ["<", ">", ">", ">"],
        )
    return resultados


def _ejecutar_integracion_interactiva(
    xs: Sequence[float],
    filas: Sequence[dict],
    *,
    permitir_omitir: bool,
) -> None:
    if permitir_omitir:
        opcion = elegir(
            "Integración de ∫ x·f'(x) dx "
            "[1=Trapecio compuesto, 2=Simpson 1/3 compuesto, 3=Simpson 3/8 compuesto, "
            "4=Comparar todos, n=omitir, Enter=1] > ",
            ("1", "2", "3", "4", "n"),
            "1",
        )
    else:
        opcion = elegir(
            "Método de integración para ∫ x·f'(x) dx "
            "[1=Trapecio compuesto, 2=Simpson 1/3 compuesto, 3=Simpson 3/8 compuesto, "
            "4=Comparar todos, Enter=1] > ",
            ("1", "2", "3", "4"),
            "1",
        )

    if opcion == "n":
        mostrar_tabla_resultados(filas)
        return

    gs = calcular_integrando_xfp(filas, mostrar_pasos=True)
    mostrar_tabla_resultados(filas, gs)

    metodo = METODOS_INTEGRACION[opcion]
    politica_impar = "trapecio"
    permitir_desiguales = True
    n = len(xs) - 1

    if metodo in {"simpson_1_3", "comparar"} and n % 2 == 1:
        cierre = elegir(
            "n es impar para Simpson 1/3. Cierre [1=Trapecio, 2=Simpson 3/8, Enter=1] > ",
            ("1", "2"),
            "1",
        )
        politica_impar = "trapecio" if cierre == "1" else "3/8"

    if metodo in {"simpson_1_3", "simpson_3_8", "comparar"} and not equiespaciados(list(xs)):
        permitir_desiguales = (
            elegir(
                "La malla tiene pasos desiguales. ¿Permitir interpolación polinomial en tramos desiguales? [s/n, Enter=s] > ",
                ("s", "n"),
                "s",
            )
            == "s"
        )

    if metodo == "comparar":
        comparar_metodos_integracion(
            xs,
            gs,
            politica_impar=politica_impar,
            permitir_desiguales=permitir_desiguales,
            mostrar_pasos=True,
        )
    else:
        integrar_tabla(
            xs,
            gs,
            metodo=metodo,
            politica_impar=politica_impar,
            permitir_desiguales=permitir_desiguales,
            mostrar_pasos=True,
        )


def resolver_problema_2_ejemplo(
    metodo: str = "trapecio",
    *,
    politica_impar: str = "trapecio",
    permitir_desiguales: bool = True,
    mostrar_pasos: bool = True,
) -> dict | list[dict]:
    """Resuelve el Problema 2 de ejemplo mostrando paso a paso, tabla e integral."""
    xs = [0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
    fs = [1.000, 1.384, 1.849, 2.417, 3.118, 3.990, 5.082, 8.189]

    filas = derivadas_segundo_orden_tabla(xs, fs)
    if mostrar_pasos:
        mostrar_pasos_derivadas(filas)
    gs = calcular_integrando_xfp(filas, mostrar_pasos=mostrar_pasos)
    if mostrar_pasos:
        mostrar_tabla_resultados(filas, gs)

    if metodo == "comparar":
        return comparar_metodos_integracion(
            xs,
            gs,
            politica_impar=politica_impar,
            permitir_desiguales=permitir_desiguales,
            mostrar_pasos=mostrar_pasos,
        )
    return integrar_tabla(
        xs,
        gs,
        metodo=metodo,
        politica_impar=politica_impar,
        permitir_desiguales=permitir_desiguales,
        mostrar_pasos=mostrar_pasos,
    )


def consola_diferenciacion() -> None:
    print("=== DIFERENCIACIÓN NUMÉRICA (2.º ORDEN) E INTEGRACIÓN ===")
    try:
        modo = elegir(
            "Entrada [1=tabla manual, 2=función f(x), 3=ejemplo Problema 2, Enter=1] > ",
            ("1", "2", "3"),
            "1",
        )
        if modo == "3":
            xs = [0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]
            fs = [1.000, 1.384, 1.849, 2.417, 3.118, 3.990, 5.082, 8.189]
            filas = derivadas_segundo_orden_tabla(xs, fs)
            mostrar_pasos_derivadas(filas)
            _ejecutar_integracion_interactiva(xs, filas, permitir_omitir=False)
            return

        if modo == "2":
            expr = leer_expresion("f(x) = ", ("x",))
            a, b = limites(leer_numero("x inicial = "), leer_numero("x final = "))
            if a >= b:
                raise ValueError("x inicial debe ser estrictamente menor que x final.")
            n = leer_entero("Cantidad de subintervalos n [Enter=4] > ", minimo=2, defecto=4)
            xs = malla(a, b, n)
            fs = [evaluar_real(expr, (x,), "f(x)") for x in xs]
        else:
            m = leer_entero("Cantidad de puntos de la tabla [Enter=3] > ", minimo=3, defecto=3)
            xs, fs = [], []
            for idx in range(m):
                xs.append(leer_numero(f"x[{idx}] = "))
                fs.append(leer_numero(f"f(x[{idx}]) = "))

        filas = derivadas_segundo_orden_tabla(xs, fs)
        mostrar_pasos_derivadas(filas)
        _ejecutar_integracion_interactiva(xs, filas, permitir_omitir=True)

    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")
    except (ValueError, ArithmeticError, ZeroDivisionError) as err:
        print(f"\nError: {err}")


if __name__ == "__main__":
    consola_diferenciacion()
