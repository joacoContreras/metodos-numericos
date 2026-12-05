"""Herramientas de consola y cálculo compartidas por la integración numérica.

No requiere paquetes externos. Los métodos trabajan en coma flotante (no son
cálculos simbólicos exactos). Acepta funciones con *, /, ^ o **, sin/sen, cos,
exp, ln/log, sqrt, abs, pi y e; los productos deben ser explícitos: 2*x.
Los números de la consola admiten fracciones y coma decimal; las expresiones
de funciones usan punto decimal. Se interpreta el AST sin ejecutar código.

Las integrales son definidas, con límites finitos. Una singularidad requiere
analizar convergencia y, si corresponde, realizar un cambio de variable antes
de ingresar la función. Partir el intervalo no elimina una singularidad.
"""

from __future__ import annotations

import ast
import math
import operator
from fractions import Fraction
from typing import Callable

Funcion = Callable[[float], float]
FUNCIONES = {
    "sin": math.sin, "sen": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "exp": math.exp, "ln": math.log, "log": math.log,
    "log10": math.log10, "sqrt": math.sqrt, "raiz": math.sqrt, "abs": abs,
}
CONSTANTES = {"pi": math.pi, "e": math.e}
OPERACIONES = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}


def numero(valor: object, nombre: str = "valor") -> float:
    """Convierte a float y rechaza NaN, infinitos y valores no reales."""
    try:
        if isinstance(valor, bool):
            raise ValueError
        real = float(valor)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{nombre} debe ser un número real finito.") from error
    if not math.isfinite(real):
        raise ValueError(f"{nombre} debe ser un número real finito.")
    return real


def parsear_numero(texto: str) -> float:
    try:
        return numero(Fraction(texto.strip().replace(",", ".")))
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise ValueError("Ingrese un número finito: -2, 1.5, 1,5 o 1/3.") from error


def formato(valor: float) -> str:
    return f"{valor:.12g}"


def entero(valor: int, nombre: str, minimo: int = 1) -> int:
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < minimo:
        raise ValueError(f"{nombre} debe ser un entero mayor o igual a {minimo}.")
    return valor


def parsear_funcion(texto: str) -> Funcion:
    """Compila únicamente aritmética y llamadas matemáticas de un argumento."""
    try:
        arbol = ast.parse(texto.strip().replace("^", "**"), mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Función inválida. Ejemplo: exp(-x^2) + 2*x.") from error
    if len(list(ast.walk(arbol))) > 200:
        raise ValueError("La expresión es demasiado larga; divídala en partes.")

    def validar(nodo: ast.AST) -> None:
        if isinstance(nodo, ast.Constant) and type(nodo.value) in (int, float):
            numero(nodo.value, "Constante")
        elif isinstance(nodo, ast.Name) and nodo.id in {"x", *CONSTANTES}:
            pass
        elif isinstance(nodo, ast.BinOp) and type(nodo.op) in OPERACIONES:
            validar(nodo.left)
            validar(nodo.right)
        elif isinstance(nodo, ast.UnaryOp) and isinstance(nodo.op, (ast.UAdd, ast.USub)):
            validar(nodo.operand)
        elif (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name)
              and nodo.func.id in FUNCIONES and len(nodo.args) == 1 and not nodo.keywords):
            validar(nodo.args[0])
        else:
            raise ValueError("Use solo x, números, aritmética y funciones matemáticas permitidas.")

    validar(arbol.body)

    def evaluar_nodo(nodo: ast.AST, x: float) -> float:
        if isinstance(nodo, ast.Constant):
            return float(nodo.value)
        if isinstance(nodo, ast.Name):
            return x if nodo.id == "x" else CONSTANTES[nodo.id]
        if isinstance(nodo, ast.BinOp):
            return OPERACIONES[type(nodo.op)](
                evaluar_nodo(nodo.left, x), evaluar_nodo(nodo.right, x)
            )
        if isinstance(nodo, ast.UnaryOp):
            valor = evaluar_nodo(nodo.operand, x)
            return -valor if isinstance(nodo.op, ast.USub) else valor
        return FUNCIONES[nodo.func.id](evaluar_nodo(nodo.args[0], x))

    return lambda x: evaluar_nodo(arbol.body, x)


def evaluar(funcion: Funcion, x: float) -> float:
    try:
        return numero(funcion(x), "f(x)")
    except (ValueError, TypeError, ArithmeticError) as error:
        raise ValueError(
            f"No se pudo evaluar f({formato(x)}): {error}. "
            "Revise el dominio o transforme la integral si hay una singularidad."
        ) from error


def limites(a: float, b: float) -> tuple[float, float]:
    a, b = numero(a, "a"), numero(b, "b")
    numero(b - a, "Longitud orientada del intervalo")
    return a, b


def malla(a: float, b: float, n: int) -> list[float]:
    a, b = limites(a, b)
    entero(n, "n")
    xs = [a + (b - a) * (i / n) for i in range(n)] + [b]
    if a != b and any(x == y for x, y in zip(xs, xs[1:])):
        raise ValueError("La malla tiene nodos indistinguibles en coma flotante; reduzca n o reescale x.")
    return xs


def validar_puntos(puntos: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Conserva la orientación ingresada; no reordena una tabla silenciosamente."""
    if len(puntos) < 2:
        raise ValueError("Se necesitan al menos dos puntos.")
    tabla = [(numero(x, "x"), numero(y, "y")) for x, y in puntos]
    signo = 1 if tabla[-1][0] > tabla[0][0] else -1
    if any(signo * (q[0] - p[0]) <= 0 for p, q in zip(tabla, tabla[1:])):
        raise ValueError("Las x deben ser estrictamente crecientes o decrecientes, sin repetirse.")
    limites(tabla[0][0], tabla[-1][0])
    return tabla


def equiespaciados(xs: list[float]) -> bool:
    """Compara pasos, evitando tolerancias basadas en el tamaño absoluto de x."""
    h = (xs[-1] - xs[0]) / (len(xs) - 1)
    # Hasta unas pocas ULP de las coordenadas; no confundir ruido con malla desigual.
    tolerancia = min(abs(h) * 1e-6, 4 * max(math.ulp(x) for x in xs))
    return all(math.isclose(y - x, h, rel_tol=1e-9, abs_tol=tolerancia)
               for x, y in zip(xs, xs[1:]))


def preparar_datos(
    funcion: Funcion | None, a: float | None, b: float | None, n: int,
    puntos: list[tuple[float, float]] | None,
) -> list[tuple[float, float]]:
    if puntos is not None:
        if funcion is not None or a is not None or b is not None:
            raise ValueError("Elija función con límites o tabla de puntos, sin mezclar entradas.")
        return validar_puntos(puntos)
    if funcion is None or a is None or b is None:
        raise ValueError("Se necesita una función y los dos límites, o una tabla de puntos.")
    a, b = limites(a, b)
    entero(n, "n")
    if a == b:
        return []  # Integral nula sin evaluar una función posiblemente indefinida allí.
    return [(x, evaluar(funcion, x)) for x in malla(a, b, n)]


def mostrar_tabla(tabla: list[tuple[float, float]], mostrar: bool) -> None:
    if mostrar:
        print("\n1. DATOS Y EVALUACIÓN DE LA FUNCIÓN")
        print("  i |             x_i |          f(x_i)")
        for i, (x, y) in enumerate(tabla):
            print(f"{i:3} | {formato(x):>15} | {formato(y):>15}")
        if tabla and tabla[-1][0] < tabla[0][0]:
            print("Límites invertidos: los pasos son negativos y conservan el signo de la integral.")


def resultado_final(
    valor: float, mostrar: bool, *, tabla: list | None = None,
    tramos: list | None = None, **extras: object,
) -> dict:
    valor = numero(valor, "Aproximación de la integral")
    if mostrar:
        print(f"\nRESULTADO: integral aproximada = {formato(valor)}")
        print("El resultado es una integral con signo; no necesariamente el área geométrica.")
    return {"integral": valor, "tabla": tabla or [], "tramos": tramos or [], **extras}


def trapecios_tabla(tabla: list[tuple[float, float]], mostrar: bool) -> dict:
    mostrar_tabla(tabla, mostrar)
    if mostrar:
        print("\n2. FÓRMULA: T_i = (x_(i+1)-x_i) * [y_i+y_(i+1)] / 2")
        print("Se suma un trapecio por intervalo; no se exige separación uniforme.")
    tramos = []
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(tabla, tabla[1:])):
        h = x1 - x0
        valor = numero(h * (y0 / 2 + y1 / 2), "Aporte del trapecio")
        tramos.append({"desde": i, "hasta": i + 1, "h": h, "integral": valor})
        if mostrar:
            print(f"\n  T_{i} = ({formato(x1)} - ({formato(x0)}))/2 "
                  f"* [({formato(y0)}) + ({formato(y1)})]")
            print(f"      = {formato(h)}/2 * ({formato(y0 + y1)}) = {formato(valor)}")
    if mostrar:
        print("\n3. SUMA DE APORTES: " + " + ".join(f"({formato(t['integral'])})" for t in tramos))
    return resultado_final(math.fsum(t["integral"] for t in tramos), mostrar,
                           tabla=tabla, tramos=tramos)


def panel_simpson(
    tabla: list[tuple[float, float]], inicio: int, mostrar: bool, desigual: bool,
) -> dict:
    """Integra el interpolante cuadrático; para pasos iguales es Simpson 1/3."""
    (x0, y0), (x1, y1), (x2, y2) = tabla[inicio:inicio + 3]
    h0, h1 = x1 - x0, x2 - x1
    if equiespaciados([x0, x1, x2]):
        h = (x2 - x0) / 2
        pesos = (h / 3, 4 * h / 3, h / 3)
        nombre = "Simpson 1/3"
        formula = "h/3 * [y_0 + 4*y_1 + y_2]"
    else:
        if not desigual:
            raise ValueError("Simpson 1/3 exige pasos iguales. Active permitir_desiguales para integrar el interpolante cuadrático.")
        largo = x2 - x0
        pesos = (largo / 6 * (2 - h1 / h0),
                 largo / 6 * (2 + h0 / h1 + h1 / h0),
                 largo / 6 * (2 - h0 / h1))
        nombre = "Interpolación cuadrática con nodos desiguales"
        formula = "(h0+h1)/6 * [(2-h1/h0)*y0 + (2+h0/h1+h1/h0)*y1 + (2-h0/h1)*y2]"
    aportes = [numero(w * y, "Aporte de Simpson") for w, y in zip(pesos, [y0, y1, y2])]
    valor = numero(math.fsum(aportes), "Panel de Simpson")
    if mostrar:
        print(f"\n  Panel {inicio}..{inicio + 2}: {nombre}")
        print(f"    h0 = {formato(h0)}; h1 = {formato(h1)}")
        print(f"    Fórmula: {formula}")
        print("    Pesos: " + ", ".join(formato(w) for w in pesos))
        print("    Sustitución: " + " + ".join(
            f"({formato(w)})*({formato(y)})" for w, y in zip(pesos, [y0, y1, y2])))
        print("    Aportes: " + " + ".join(f"({formato(v)})" for v in aportes))
        print(f"    Integral del panel = {formato(valor)}")
        if nombre != "Simpson 1/3":
            print("    Exacto para grado <= 2; no se garantiza exactitud cúbica ni orden 4.")
            if any(w * (x2 - x0) < 0 for w in pesos):
                print("    Hay pesos de signo contrario al intervalo por el desequilibrio de los pasos.")
    return {"desde": inicio, "hasta": inicio + 2, "metodo": nombre,
            "pesos": pesos, "integral": valor}


def legendre_y_derivada(n: int, t: float) -> tuple[float, float]:
    """Recurrencia de P_k y P'_k sin división por 1-t²."""
    anterior, actual, d_anterior, d_actual = 1.0, t, 0.0, 1.0
    if n == 0:
        return anterior, d_anterior
    for k in range(2, n + 1):
        siguiente = ((2 * k - 1) * t * actual - (k - 1) * anterior) / k
        d_siguiente = ((2 * k - 1) * (actual + t * d_actual) - (k - 1) * d_anterior) / k
        anterior, actual = actual, siguiente
        d_anterior, d_actual = d_actual, d_siguiente
    return actual, d_actual


def regla_legendre(
    n: int, mostrar_pasos: bool = True, *, tolerancia: float = 1e-14,
    max_iter: int = 100,
) -> tuple[list[float], list[float]]:
    """Construye los n nodos por Newton con límite de iteraciones y simetría."""
    entero(n, "Cantidad de nodos")
    entero(max_iter, "max_iter")
    tolerancia = numero(tolerancia, "Tolerancia de Newton")
    if not 0 < tolerancia < 1:
        raise ValueError("La tolerancia de Newton debe estar entre 0 y 1.")
    if mostrar_pasos:
        print(f"\nCONSTRUCCIÓN DE GAUSS-LEGENDRE CON {n} NODOS")
        print("P_0(t)=1; P_1(t)=t")
        print("P_k(t)=[(2*k-1)*t*P_(k-1)(t)-(k-1)*P_(k-2)(t)]/k")
        print("Raíces por Newton: t_nuevo = t - P_n(t)/P'_n(t).")
    nodos, pesos = [0.0] * n, [0.0] * n
    for i in range((n + 1) // 2):
        t = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        if mostrar_pasos:
            print(f"\nRaíz {i + 1}: semilla cos(pi*({i}+3/4)/({n}+1/2)) = {formato(t)}")
        for k in range(1, max_iter + 1):
            p, dp = legendre_y_derivada(n, t)
            if dp == 0:
                raise ValueError("Derivada de Legendre nula durante Newton.")
            nuevo = numero(t - p / dp, "Raíz de Legendre")
            if mostrar_pasos:
                print(f"  {k}: t={formato(t)}; P={formato(p)}; P'={formato(dp)}; "
                      f"t_nuevo={formato(nuevo)}; cambio={abs(nuevo - t):.3e}")
            cambio = abs(nuevo - t)
            t = nuevo
            if cambio <= tolerancia:
                break
        else:
            raise ValueError("Newton no convergió al construir los nodos de Legendre.")
        if n % 2 and i == n // 2:
            t = 0.0
        if not -1 < t < 1:
            raise ValueError("Raíz de Legendre fuera de (-1,1); revise la tolerancia.")
        p, dp = legendre_y_derivada(n, t)
        if abs(p / dp) > max(tolerancia * 2, 1e-14):
            raise ValueError("La raíz no satisface la tolerancia solicitada.")
        w = 2 / ((1 - t * t) * dp * dp)
        nodos[i], nodos[n - 1 - i] = -t, t
        pesos[i] = pesos[n - 1 - i] = w
        if mostrar_pasos:
            print(f"  w = 2/[(1-t²)*(P'_{n}(t))²] = {formato(w)}; se usa simetría ±t.")
    if any(a >= b for a, b in zip(nodos, nodos[1:])):
        raise ValueError("Se obtuvieron raíces repetidas o desordenadas; reduzca la tolerancia.")
    if mostrar_pasos:
        print(f"\nControl de pesos: suma(w_i) = {formato(math.fsum(pesos))} (esperado: 2).")
        print(f"Exactitud teórica: polinomios de grado <= {2*n - 1}, con peso 1 en [-1,1].")
    return nodos, pesos


def aplicar_cuadratura(
    funcion: Funcion, a: float, b: float, nodos: list[float], pesos: list[float],
    *, paneles: int = 1, mostrar_pasos: bool = True,
) -> dict:
    """Aplica una regla para peso 1 en [-1,1] mediante cambio afín por panel."""
    a, b = limites(a, b)
    entero(paneles, "Cantidad de paneles")
    if not nodos or len(nodos) != len(pesos):
        raise ValueError("Se necesita al menos un nodo y un peso por nodo.")
    nodos = [numero(t, "Nodo") for t in nodos]
    pesos = [numero(w, "Peso") for w in pesos]
    if any(not -1 <= t <= 1 for t in nodos) or len(set(nodos)) != len(nodos):
        raise ValueError("Los nodos deben ser distintos y pertenecer a [-1,1].")
    if a == b:
        return resultado_final(0.0, mostrar_pasos)
    if mostrar_pasos:
        print("\nCAMBIO DE VARIABLE EN CADA PANEL")
        print("x = c + d*t; c = (izquierda+derecha)/2; d = (derecha-izquierda)/2")
        print("dx = d*dt; integral del panel ≈ d * suma(w_i*f(c+d*t_i))")
        print("Los pesos corresponden a peso 1 en [-1,1].")
        print(f"Suma de pesos = {formato(math.fsum(pesos))}; para integrar constantes debe ser 2.")
    bordes = malla(a, b, paneles)
    tramos = []
    for j, (izq, der) in enumerate(zip(bordes, bordes[1:])):
        d, c = (der - izq) / 2, izq + (der - izq) / 2
        if d == 0:
            raise ValueError("El semiancho del panel se perdió por redondeo; reescale x.")
        filas, aportes = [], []
        if mostrar_pasos:
            print(f"\nPanel {j + 1}: [{formato(izq)}, {formato(der)}]; "
                  f"c={formato(c)}, d={formato(d)}")
            print(" i | t_i | w_i | x_i = c+d*t_i | f(x_i) | w_i*f(x_i)")
        for i, (t, w) in enumerate(zip(nodos, pesos)):
            x = c + d * t
            if not min(izq, der) <= x <= max(izq, der):
                raise ValueError("Un nodo transformado salió del panel por redondeo; reescale x.")
            y = evaluar(funcion, x)
            aporte = numero(w * y, "Aporte de cuadratura")
            filas.append({"t": t, "peso": w, "x": x, "y": y, "aporte": aporte})
            aportes.append(aporte)
            if mostrar_pasos:
                print(f" {i} | {formato(t)} | {formato(w)} | {formato(x)} | "
                      f"{formato(y)} | {formato(aporte)}")
        suma = math.fsum(aportes)
        valor = numero(d * suma, "Integral del panel")
        tramos.append({"a": izq, "b": der, "evaluaciones": filas, "integral": valor})
        if mostrar_pasos:
            print("  Suma ponderada = " + " + ".join(f"({formato(v)})" for v in aportes)
                  + f" = {formato(suma)}")
            print(f"  I_{j + 1} = ({formato(d)})*({formato(suma)}) = {formato(valor)}")
    return resultado_final(math.fsum(t["integral"] for t in tramos), mostrar_pasos,
                           tramos=tramos, nodos=nodos, pesos=pesos)


def leer_numero(mensaje: str, defecto: float | None = None) -> float:
    while True:
        entrada = input(mensaje).strip()
        if not entrada and defecto is not None:
            return defecto
        try:
            return parsear_numero(entrada)
        except ValueError as error:
            print(f"Error: {error}")


def leer_entero(mensaje: str, minimo: int = 1, defecto: int | None = None) -> int:
    while True:
        entrada = input(mensaje).strip()
        try:
            valor = defecto if not entrada and defecto is not None else int(entrada)
            return entero(valor, "El valor", minimo)
        except ValueError as error:
            print(f"Error: ingrese un entero >= {minimo}. {error}")


def elegir(mensaje: str, opciones: tuple[str, ...], defecto: str) -> str:
    while True:
        valor = input(mensaje).strip().lower() or defecto
        if valor in opciones:
            return valor
        print("Opciones válidas: " + ", ".join(opciones))


def leer_funcion() -> Funcion:
    print("Funciones: sin/sen, cos, tan, exp, ln/log, sqrt, abs; constantes pi y e.")
    print("Use punto decimal, productos explícitos y ^ o **. Ejemplo: exp(-x^2) + 2*x.")
    while True:
        try:
            return parsear_funcion(input("f(x) = "))
        except ValueError as error:
            print(f"Error: {error}")


def leer_tabla(cantidad: int | None = None) -> list[tuple[float, float]]:
    while True:
        n = cantidad if cantidad is not None else leer_entero("Cantidad de puntos (>=2): ", 2)
        print("Ingrese las filas en orden creciente o decreciente (define el signo).")
        print("Formato: x y o x; y. Ejemplo: 1/2; 2,75")
        puntos = []
        for i in range(n):
            while True:
                entrada = input(f"Punto {i}: ")
                partes = entrada.split(";") if ";" in entrada else entrada.split()
                try:
                    if len(partes) != 2:
                        raise ValueError("Ingrese exactamente x e y.")
                    puntos.append(tuple(parsear_numero(p) for p in partes))
                    break
                except ValueError as error:
                    print(f"Error: {error}")
        try:
            return validar_puntos(puntos)
        except ValueError as error:
            print(f"Error: {error} Vuelva a ingresar la tabla.")


def leer_cortes(a: float, b: float) -> list[float]:
    """Puntos conocidos de cambio de fórmula o falta de suavidad."""
    while True:
        texto = input("Puntos interiores para dividir el intervalo (separados por ;, Enter = ninguno): ").strip()
        try:
            cortes = [parsear_numero(p) for p in texto.split(";")] if texto else []
            if len(set(cortes)) != len(cortes) or any(not min(a, b) < x < max(a, b) for x in cortes):
                raise ValueError("Los cortes deben ser distintos y estrictamente interiores.")
            return sorted(cortes, reverse=b < a)
        except ValueError as error:
            print(f"Error: {error}")


def mostrar_referencia(valor: float) -> None:
    while True:
        entrada = input("Integral exacta/de referencia conocida (opcional, Enter = omitir): ").strip()
        if not entrada:
            return
        try:
            referencia = parsear_numero(entrada)
            error = abs(valor - referencia)
            print(f"Error absoluto respecto de la referencia: {formato(error)}")
            if referencia:
                print(f"Error relativo porcentual: {formato(error / abs(referencia) * 100)} %")
            else:
                print("Error relativo porcentual indefinido: referencia igual a cero.")
            return
        except ValueError as error:
            print(f"Error: {error}")


def ejecutar_consola(titulo: str, resolver: Callable[[], float]) -> None:
    print(f"=== {titulo} ===")
    print("Integrales definidas con límites finitos. Los cálculos usan coma flotante.")
    try:
        mostrar_referencia(resolver())
    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")
    except (ValueError, ArithmeticError) as error:
        print(f"\nNo se pudo completar la integración: {error}")


def integrar_por_tramos(
    resolver: Callable[[float, float, bool], dict], bordes: list[float],
    mostrar_pasos: bool = True,
) -> float:
    valores = []
    for i, (a, b) in enumerate(zip(bordes, bordes[1:])):
        if mostrar_pasos:
            print(f"\nTRAMO {i + 1}: integral entre {formato(a)} y {formato(b)}")
        valores.append(resolver(a, b, mostrar_pasos)["integral"])
    total = numero(math.fsum(valores), "Integral total")
    if mostrar_pasos and len(valores) > 1:
        print("\nSUMA DE TRAMOS: " + " + ".join(f"({formato(v)})" for v in valores))
        print(f"INTEGRAL TOTAL APROXIMADA = {formato(total)}")
    return total


def refinar_malla(
    calcular: Callable[[int], float], n: int, tolerancia: float, max_refinamientos: int,
) -> dict:
    """Compara mallas duplicando n; la diferencia no es una cota certificada."""
    entero(n, "n inicial")
    entero(max_refinamientos, "Máximo de refinamientos")
    tolerancia = numero(tolerancia, "Tolerancia absoluta")
    if tolerancia <= 0:
        raise ValueError("La tolerancia absoluta debe ser positiva.")
    anterior = numero(calcular(n), "Integral inicial")
    historial = []
    print("\nREFINAMIENTO: se duplica la cantidad de subintervalos/paneles.")
    print("Se detiene cuando |I(2*n)-I(n)| <= tolerancia absoluta.")
    print("Es un indicador de estabilidad; puede fallar por singularidades u oscilaciones.")
    for k in range(1, max_refinamientos + 1):
        n *= 2
        actual = numero(calcular(n), "Integral refinada")
        diferencia = abs(actual - anterior)
        print(f"  {k}: n={n}; I={formato(actual)}; cambio={diferencia:.6e}")
        historial.append({"n": n, "integral": actual, "diferencia": diferencia})
        if diferencia <= tolerancia:
            print("Se cumplió el criterio de diferencia entre mallas (no certifica el error real).")
            return {"integral": actual, "n": n, "estado": "criterio_cumplido", "historial": historial}
        anterior = actual
    print("Se alcanzó el máximo de refinamientos SIN cumplir la tolerancia solicitada.")
    return {"integral": anterior, "n": n, "estado": "max_refinamientos", "historial": historial}


def consola_newton_cotes(
    metodo: Callable[..., dict], *, cantidad: int | None = None, compuesta: bool = False,
    simpson: bool = False,
) -> float:
    """Flujo de función/tabla común a trapecios y Simpson, con opciones explícitas."""
    modo = elegir("Entrada: 1=función, 2=tabla [Enter=1]: ", ("1", "2"), "1")
    funcion, puntos, bordes = None, None, []
    if modo == "2":
        puntos = leer_tabla(cantidad)
    else:
        funcion = leer_funcion()
        a, b = leer_numero("Límite inicial a: "), leer_numero("Límite final b: ")
        limites(a, b)
        bordes = [a, *leer_cortes(a, b), b]
        print("Se aplicará el método por separado en cada tramo indicado.")
    opciones = {}
    if simpson:
        print("Simpson 1/3 clásico requiere pasos iguales en cada par de subintervalos.")
        opciones["permitir_desiguales"] = elegir(
            "¿Permitir interpolación cuadrática para pasos desiguales? [s/n, Enter=n]: ",
            ("s", "n"), "n") == "s"
    if simpson and compuesta:
        print("Si n es impar: error=exigir n par; 3/8=usar Simpson 3/8 en los últimos 3;")
        print("trapecio=usar un trapecio en el último subintervalo (reduce el orden).")
        opciones["politica_impar"] = elegir(
            "Tratamiento de n impar [error/3/8/trapecio, Enter=error]: ",
            ("error", "3/8", "trapecio"), "error")
    if puntos is not None:
        return metodo(puntos=puntos, **opciones)["integral"]
    n = 1
    if compuesta:
        n = leer_entero("Subintervalos n por tramo [Enter=2]: ", defecto=2)

    def calcular(cantidad_n: int, mostrar: bool) -> float:
        def resolver(a: float, b: float, pasos: bool) -> dict:
            return metodo(funcion, a, b, mostrar_pasos=pasos,
                          **({"n": cantidad_n} if compuesta else {}), **opciones)
        return integrar_por_tramos(resolver, bordes, mostrar)

    valor = calcular(n, True)
    if compuesta and elegir("¿Refinar duplicando n? [s/n, Enter=n]: ", ("s", "n"), "n") == "s":
        tol = leer_numero("Tolerancia absoluta [Enter=0.000001]: ", 1e-6)
        maximo = leer_entero("Máximo de refinamientos [Enter=8]: ", defecto=8)
        refinado = refinar_malla(lambda k: calcular(k, False), n, tol, maximo)
        print("\nDESARROLLO CON LA MALLA FINAL")
        valor = calcular(refinado["n"], True)
    return valor
