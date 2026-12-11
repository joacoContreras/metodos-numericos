"""Simpson compuesto con políticas explícitas para mallas no habituales.

Ejecutar: python3 integracion-simpson-compuesto.py
n es la cantidad de SUBINTERVALOS, no de puntos. Por defecto debe ser par.
politica_impar='3/8': combina 1/3 con un panel 3/8 final (requiere n>=3 y
los últimos tres pasos iguales). politica_impar='trapecio': último paso por
trapecio, con pérdida del orden global. 'error' exige n par.
permitir_desiguales=True permite la variante cuadrática en cada par de pasos;
no supone la exactitud cúbica ni la cota clásica de Simpson para esos pares.
Con malla uniforme, n par y |f''''|<=M: |error|<=M*|b-a|*h⁴/180.
"""

from __future__ import annotations

import math

from integracion_comun import (
    Funcion, consola_newton_cotes, ejecutar_consola, entero, equiespaciados,
    formato, mostrar_tabla, numero, panel_simpson, parsear_funcion,
    parsear_numero, preparar_datos, resultado_final,
)

# --- ENTRADA DESDE EL CÓDIGO (opcional) ---
# Cambie USAR_ENTRADA_EN_CODIGO = True para ejecutar con estos datos sin usar la consola.
USAR_ENTRADA_EN_CODIGO = False

# Opción 1: tabla de puntos (x, y). Si no está vacía, se usa en lugar de FUNCION_EN_CODIGO.
PUNTOS_EN_CODIGO: list[tuple[float, float]] = [
    # (0.0, 0.0),
    # (0.5, 0.25),
    # (1.0, 1.0),
    (1 , 5.381),
    (1.1, 6.527),
    (1.2, 7.636),
    (1.3, 8.672),
    (1.4, 9.592),
    (1.5, 10.333),
    (1.6, 10.853),
    (1.7, 11.123),
    (1.8, 11.134),
    (1.9, 10.899),
    (2 , 10.435)
]

# Opción 2: función (texto como "x^3" o función Python), límites y cantidad de subintervalos n.
FUNCION_EN_CODIGO: str | Funcion | None = None
A_EN_CODIGO: float | None = None
B_EN_CODIGO: float | None = None
N_EN_CODIGO: int = 2

# Opciones compartidas:
POLITICA_IMPAR_EN_CODIGO: str = "error"       # "error", "3/8" o "trapecio"
PERMITIR_DESIGUALES_EN_CODIGO: bool = False   # True si los nodos x no están equiespaciados
REFERENCIA_EXACTA_EN_CODIGO: float | str | None = None  # Opcional, ej. 0.25 o "1/4"


def simpson_compuesto(
    funcion: Funcion | None = None, a: float | None = None, b: float | None = None,
    n: int = 2, *, puntos: list[tuple[float, float]] | None = None,
    politica_impar: str = "error", permitir_desiguales: bool = False,
    mostrar_pasos: bool = True,
) -> dict:
    """Suma paneles de 1/3 y, si se solicita, trata una cola impar."""
    entero(n, "n")
    if politica_impar not in {"error", "3/8", "trapecio"}:
        raise ValueError("politica_impar debe ser 'error', '3/8' o 'trapecio'.")
    # Validar n antes de evaluar f; con tabla se deduce n de sus filas.
    cantidad = len(puntos) - 1 if puntos is not None else n
    if cantidad % 2:
        if politica_impar == "error":
            raise ValueError("Simpson compuesto requiere n par; elija otra política para n impar.")
        if politica_impar == "3/8" and cantidad < 3:
            raise ValueError("El cierre con Simpson 3/8 requiere al menos 3 subintervalos.")
    tabla = preparar_datos(funcion, a, b, n, puntos)
    if not tabla:
        if mostrar_pasos:
            print("a = b: integral cero sin evaluar f.")
        return resultado_final(0.0, mostrar_pasos)
    cantidad = len(tabla) - 1
    mostrar_tabla(tabla, mostrar_pasos)
    if mostrar_pasos:
        print(f"\n2. PARTICIÓN EN PANELES: {cantidad} subintervalos; {len(tabla)} puntos.")
        if cantidad % 2 == 0 and equiespaciados([x for x, _ in tabla]):
            print("S = h/3 * [y_0 + 4*(y_1+y_3+...) + 2*(y_2+y_4+...) + y_n].")
        if cantidad % 2:
            print(f"Cantidad impar: política elegida = {politica_impar}.")
            if politica_impar == "trapecio":
                print("La mezcla con trapecio pierde el orden 4 y la exactitud cúbica.")
    fin_pares = cantidad if cantidad % 2 == 0 else cantidad - (3 if politica_impar == "3/8" else 1)
    tramos = [panel_simpson(tabla, i, mostrar_pasos, permitir_desiguales)
              for i in range(0, fin_pares, 2)]
    if cantidad % 2:
        if politica_impar == "3/8":
            cola = tabla[-4:]
            xs = [x for x, _ in cola]
            if not equiespaciados(xs):
                raise ValueError("El panel final 3/8 exige tres pasos iguales; cambie la tabla o use cierre por trapecio.")
            h = (xs[-1] - xs[0]) / 3
            pesos = [3 * h / 8 * c for c in (1, 3, 3, 1)]
            valor = math.fsum(numero(w * y, "Aporte 3/8") for w, (_, y) in zip(pesos, cola))
            nombre = "Simpson 3/8"
            if mostrar_pasos:
                print(f"\n  Panel final {cantidad-3}..{cantidad}: Simpson 3/8")
                print(f"    h = {formato(h)}; S_3/8 = 3*h/8 * [y_0+3*y_1+3*y_2+y_3]")
                print("    Sustitución: " + " + ".join(
                    f"({formato(w)})*({formato(y)})" for w, (_, y) in zip(pesos, cola)))
        else:
            (x0, y0), (x1, y1) = tabla[-2:]
            pesos = [(x1 - x0) / 2] * 2
            valor = numero((x1 - x0) * (y0 / 2 + y1 / 2), "Trapecio final")
            nombre = "Trapecio"
            if mostrar_pasos:
                print(f"\n  Último subintervalo: T = ({formato(x1)}-({formato(x0)}))/2 "
                      f"* [({formato(y0)})+({formato(y1)})]")
        if mostrar_pasos:
            print(f"    Aporte final = {formato(valor)}")
        tramos.append({"desde": fin_pares, "hasta": cantidad,
                       "metodo": nombre, "pesos": pesos, "integral": valor})
    if mostrar_pasos:
        print("\n3. SUMA DE PANELES: " + " + ".join(f"({formato(t['integral'])})" for t in tramos))
    return resultado_final(math.fsum(t["integral"] for t in tramos), mostrar_pasos,
                           tabla=tabla, tramos=tramos, politica_impar=politica_impar)


def _calcular_desde_codigo() -> dict:
    """Resuelve Simpson compuesto usando las constantes definidas en el archivo."""
    if PUNTOS_EN_CODIGO:
        return simpson_compuesto(
            puntos=PUNTOS_EN_CODIGO,
            politica_impar=POLITICA_IMPAR_EN_CODIGO,
            permitir_desiguales=PERMITIR_DESIGUALES_EN_CODIGO,
            mostrar_pasos=True,
        )
    if FUNCION_EN_CODIGO is None:
        raise ValueError(
            "Defina PUNTOS_EN_CODIGO o FUNCION_EN_CODIGO (junto con A_EN_CODIGO y B_EN_CODIGO)."
        )
    if A_EN_CODIGO is None or B_EN_CODIGO is None:
        raise ValueError("Debe definir A_EN_CODIGO y B_EN_CODIGO cuando usa FUNCION_EN_CODIGO.")
    funcion = (
        parsear_funcion(FUNCION_EN_CODIGO)
        if isinstance(FUNCION_EN_CODIGO, str)
        else FUNCION_EN_CODIGO
    )
    return simpson_compuesto(
        funcion=funcion,
        a=A_EN_CODIGO,
        b=B_EN_CODIGO,
        n=N_EN_CODIGO,
        politica_impar=POLITICA_IMPAR_EN_CODIGO,
        permitir_desiguales=PERMITIR_DESIGUALES_EN_CODIGO,
        mostrar_pasos=True,
    )


def ejecutar_desde_codigo() -> float | None:
    """Ejecuta Simpson compuesto sin pedir datos por consola."""
    print("=== REGLA DE SIMPSON COMPUESTA (ENTRADA EN CÓDIGO) ===")
    print("Integrales definidas con límites finitos. Los cálculos usan coma flotante.")
    try:
        valor = _calcular_desde_codigo()["integral"]
        if REFERENCIA_EXACTA_EN_CODIGO is not None:
            referencia = (
                parsear_numero(REFERENCIA_EXACTA_EN_CODIGO)
                if isinstance(REFERENCIA_EXACTA_EN_CODIGO, str)
                else numero(REFERENCIA_EXACTA_EN_CODIGO, "Referencia exacta")
            )
            error = abs(valor - referencia)
            print(f"Error absoluto respecto de la referencia: {formato(error)}")
            if referencia:
                print(f"Error relativo porcentual: {formato(error / abs(referencia) * 100)} %")
            else:
                print("Error relativo porcentual indefinido: referencia igual a cero.")
        return valor
    except (ValueError, ArithmeticError) as error:
        print(f"\nNo se pudo completar la integración: {error}")
        return None


def main() -> None:
    if USAR_ENTRADA_EN_CODIGO:
        ejecutar_desde_codigo()
        return
    ejecutar_consola("REGLA DE SIMPSON COMPUESTA", lambda: consola_newton_cotes(
        simpson_compuesto, compuesta=True, simpson=True))


if __name__ == "__main__":
    main()
