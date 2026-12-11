"""Problemas de valor inicial escalares, sistemas y reducción de orden superior."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable, NamedTuple, Sequence

from numericos_comun import (
    Funcion, calcular_errores, elegir, entero, evaluar_real, formato, leer_entero,
    leer_expresion, leer_numero, limites, malla, mostrar_errores, numero,
)

Ecuacion = Callable[..., float]
Vector = tuple[float, ...]
Referencia = Funcion | float | None
Coeficiente = int | float | Fraction


class MetodoRK(NamedTuple):
    nombre: str
    orden: int
    a: tuple[tuple[Coeficiente, ...], ...]
    b: tuple[Coeficiente, ...]
    correcciones: int = 1


MITAD = Fraction(1, 2)
TERCIO = Fraction(1, 3)
EULER = MetodoRK("Euler", 1, ((),), (1,))
HEUN = MetodoRK("Heun", 2, ((), (1,)), (MITAD, MITAD))
PUNTO_MEDIO = MetodoRK("Punto medio", 2, ((), (MITAD,)), (0, 1))
RALSTON = MetodoRK("Ralston", 2, ((), (2 * TERCIO,)), (Fraction(1, 4), Fraction(3, 4)))
RK4_CLASICO = MetodoRK("RK4 clásico", 4, ((), (MITAD,), (0, MITAD), (0, 0, 1)),
                       (Fraction(1, 6), TERCIO, TERCIO, Fraction(1, 6)))
RK4_TRES_OCTAVOS = MetodoRK("RK4 de 3/8", 4, ((), (TERCIO,), (-TERCIO, 1), (1, -1, 1)),
                            (Fraction(1, 8), Fraction(3, 8), Fraction(3, 8), Fraction(1, 8)))


def metodo_heun(correcciones: int = 1) -> MetodoRK:
    return HEUN._replace(correcciones=entero(correcciones, "Cantidad de correcciones"))


def metodo_rk2(c2: float = 1.0) -> MetodoRK:
    """Familia explícita de orden dos con a21=c2 y b2=1/(2*c2)."""
    c2 = numero(c2, "c2")
    if c2 == 0:
        raise ValueError("c2 debe ser distinto de cero para construir RK2.")
    conocidos = {1.0: HEUN, 0.5: PUNTO_MEDIO, 2 / 3: RALSTON}
    if c2 in conocidos:
        metodo = conocidos[c2]
        return metodo._replace(nombre=f"RK2 ({metodo.nombre})")
    b2 = numero(0.5 / c2, "Coeficiente b2 de RK2")
    b1 = 1 - b2
    if not math.isclose(b1 + b2, 1):
        raise ValueError("c2 es demasiado pequeño para representar pesos de RK2 que sumen 1.")
    return MetodoRK(f"RK2 con c2 = {formato(c2)}", 2, ((), (c2,)), (b1, b2))


def metodo_rk4(variante: str = "clasico") -> MetodoRK:
    if variante == "clasico":
        return RK4_CLASICO
    if variante == "3/8":
        return RK4_TRES_OCTAVOS
    raise ValueError("La variante de RK4 debe ser clasico o 3/8.")


def malla_edo(x0: float, xf: float, n: int | None, h: float | None) -> list[float]:
    x0, xf = limites(x0, xf)
    if h is None:
        n = entero(10 if n is None else n, "Cantidad de pasos")
        return malla(x0, xf, n) if x0 != xf else [x0]
    if n is not None:
        raise ValueError("Indique la cantidad de pasos n o el tamaño de paso |h|.")
    h = numero(h, "Tamaño de paso")
    if h <= 0:
        raise ValueError("Ingrese un tamaño de paso positivo. El intervalo determina el signo.")
    if x0 == xf:
        return [x0]

    longitud = xf - x0
    sentido = 1 if longitud > 0 else -1
    cociente = numero(abs(longitud) / h, "Cantidad de pasos")
    # Evita un paso residual cuando el cociente redondea justo por encima de un entero.
    cantidad = max(1, math.ceil(math.nextafter(cociente, 0.0)))
    xs = [x0]
    for i in range(1, cantidad):
        x = x0 + sentido * (h * i)
        if sentido * (xf - x) <= 0:
            break
        if x == xs[-1]:
            raise ValueError("La malla tiene pasos indistinguibles en coma flotante. Aumente |h| o reescale x.")
        xs.append(x)
    xs.append(xf)
    return xs


def formato_vector(estado: Vector) -> str:
    if len(estado) == 1:
        return formato(estado[0])
    return "(" + ", ".join(map(formato, estado)) + ")"


def formato_coeficiente(coeficiente: Coeficiente) -> str:
    return formato(coeficiente) if isinstance(coeficiente, float) else str(coeficiente)


def expresion_ponderada(pesos: Sequence[Coeficiente], terminos: Sequence[str]) -> str:
    partes = [termino if peso == 1 else f"({formato_coeficiente(peso)})*{termino}"
              for peso, termino in zip(pesos, terminos) if peso]
    return " + ".join(partes) or "0"


def actualizar(estado: Vector, h: float, pesos: Sequence[Coeficiente], etapas: Sequence[Vector]) -> Vector:
    terminos = [(float(peso), k) for peso, k in zip(pesos, etapas, strict=True) if peso]
    return tuple(numero(y + h * math.fsum(peso * k[j] for peso, k in terminos), "Estado de la EDO")
                 for j, y in enumerate(estado))


def mostrar_metodo(metodo: MetodoRK, xs: list[float], y0: Vector, nombres: tuple[str, ...]) -> None:
    print(f"\n1. DATOS Y FÓRMULAS   {metodo.nombre} (orden global {metodo.orden})")
    print(f"x inicial = {formato(xs[0])} | x final = {formato(xs[-1])} | pasos = {len(xs) - 1}")
    print(f"Y = {', '.join(nombres)} | Y inicial = {formato_vector(y0)}")
    print("En cada paso h = x_(n+1) − x_n y las k representan pendientes.")
    etapas = [f"k{i}" for i in range(1, len(metodo.b) + 1)]
    print("  k1 = F(x_n, Y_n)")
    for i, pesos in enumerate(metodo.a[1:], start=2):
        suma = expresion_ponderada(pesos, etapas)
        c = formato_coeficiente(sum(pesos))
        print(f"  k{i} = F(x_n + ({c})*h, Y_n + h*[{suma}])")
    print(f"  Y_(n+1) = Y_n + h*[{expresion_ponderada(metodo.b, etapas)}]")
    if metodo.correcciones > 1:
        print(f"  Correcciones de Heun por paso = {metodo.correcciones}.")
        print("  Cada corrección vuelve a evaluar la pendiente final con el último Y_(n+1).")


def paso_rk(
    ecuaciones: Sequence[Ecuacion], x: float, siguiente: float, estado: Vector,
    metodo: MetodoRK, mostrar: bool,
) -> Vector:
    h = siguiente - x
    etapas = []

    def pendiente(x_etapa: float, y_etapa: Vector) -> Vector:
        return tuple(evaluar_real(ecuacion, (x_etapa, *y_etapa), f"F_{j}")
                     for j, ecuacion in enumerate(ecuaciones, start=1))

    for i, pesos in enumerate(metodo.a, start=1):
        c = sum(pesos)
        x_etapa = siguiente if c == 1 else numero(x + float(c) * h, "Abscisa de la etapa")
        y_etapa = actualizar(estado, h, pesos, etapas) if pesos else estado
        if mostrar and pesos:
            terminos = expresion_ponderada(pesos, list(map(formato_vector, etapas)))
            print(f"  x de k{i} = {formato(x)} + ({formato_coeficiente(c)})*({formato(h)}) = {formato(x_etapa)}")
            print(f"  Y de k{i} = {formato_vector(estado)} + ({formato(h)})*[{terminos}] = {formato_vector(y_etapa)}")
        k = pendiente(x_etapa, y_etapa)
        etapas.append(k)
        if mostrar:
            print(f"  k{i} = F({formato(x_etapa)}, {formato_vector(y_etapa)}) = {formato_vector(k)}")

    estimado = actualizar(estado, h, metodo.b, etapas)
    if mostrar:
        terminos = expresion_ponderada(metodo.b, list(map(formato_vector, etapas)))
        print(f"  Y_(n+1) = {formato_vector(estado)} + ({formato(h)})*[{terminos}] = {formato_vector(estimado)}")
    for correccion in range(2, metodo.correcciones + 1):
        k_final = pendiente(siguiente, estimado)
        nuevo = actualizar(estado, h, metodo.b, (etapas[0], k_final))
        if mostrar:
            print(f"  Corrección {correccion}. F({formato(siguiente)}, {formato_vector(estimado)}) "
                  f"= {formato_vector(k_final)}")
            terminos = expresion_ponderada(metodo.b, [formato_vector(etapas[0]), formato_vector(k_final)])
            print(f"  Y_(n+1) = {formato_vector(estado)} + ({formato(h)})*[{terminos}] = {formato_vector(nuevo)}")
        estimado = nuevo
    return estimado


def mostrar_solucion(historial: list[dict], nombres: tuple[str, ...]) -> None:
    con_referencia = any(error["exacto"] is not None for fila in historial for error in fila["errores"])
    ancho = max(8, max(map(len, nombres)))
    columnas = f"{'n':>4} | {'x':>15} | {'Variable':<{ancho}} | {'Aproximación':>15}"
    if con_referencia:
        columnas += f" | {'Valor exacto':>15} | {'Error absoluto':>15} | {'Error %':>15}"
    print("\n3. TABLA DE SOLUCIÓN")
    print(columnas)
    for fila in historial:
        for nombre, y, error in zip(nombres, fila["y"], fila["errores"]):
            linea = f"{fila['paso']:4} | {formato(fila['x'], 8):>15} | {nombre:<{ancho}} | {formato(y, 8):>15}"
            if con_referencia:
                for clave in ("exacto", "error_exacto", "error_porcentual"):
                    valor = error[clave]
                    texto = "—" if valor is None else formato(valor, 8)
                    linea += f" | {texto:>15}"
            print(linea)
    final = historial[-1]
    print(f"\nRESULTADO   x = {formato(final['x'])}")
    for nombre, y, error in zip(nombres, final["y"], final["errores"]):
        print(f"  {nombre} ≈ {formato(y)}")
        if con_referencia:
            mostrar_errores(error, "    ")
    if not con_referencia:
        print("Sin valor de referencia para calcular el error verdadero.")


def resolver_sistema(
    ecuaciones: Sequence[Ecuacion], x0: float, y0: Sequence[float], xf: float, *,
    metodo: MetodoRK = RK4_CLASICO, n: int | None = None, h: float | None = None,
    referencias: Sequence[Referencia] | None = None, nombres: Sequence[str] | None = None,
    pasos_visibles: int | None = 3, mostrar_pasos: bool = True,
) -> dict:
    """Resuelve Y'=F(x,Y). Cada F_j recibe (x, y1, ..., ym).

    Las referencias dadas como función se evalúan en cada nodo. Las referencias
    numéricas se usan en xf. `pasos_visibles=None` muestra el desarrollo completo.
    """
    dimension = len(y0)
    if dimension == 0 or len(ecuaciones) != dimension:
        raise ValueError("Ingrese una ecuación y un valor inicial por componente.")
    estado = tuple(numero(y, "Condición inicial") for y in y0)
    nombres = tuple(nombres) if nombres is not None else tuple(f"y{i}" for i in range(1, dimension + 1))
    referencias = tuple(referencias) if referencias is not None else (None,) * dimension
    if len(referencias) != dimension or len(nombres) != dimension:
        raise ValueError("La cantidad de referencias y nombres debe coincidir con la dimensión del sistema.")
    referencias = tuple(r if callable(r) or r is None else numero(r, "Referencia exacta") for r in referencias)
    if pasos_visibles is not None:
        entero(pasos_visibles, "Cantidad de pasos visibles", 0)
    xs = malla_edo(x0, xf, n, h)
    if mostrar_pasos:
        mostrar_metodo(metodo, xs, estado, nombres)
        print("\n2. DESARROLLO POR PASOS")
        if len(xs) == 1:
            print("El punto final coincide con el inicial.")

    historial = [{"paso": 0, "x": xs[0], "h": None, "y": estado}]
    for i, (x, siguiente) in enumerate(zip(xs, xs[1:]), start=1):
        mostrar = mostrar_pasos and (pasos_visibles is None or i <= pasos_visibles)
        if mostrar:
            print(f"\nPaso {i}   x = {formato(x)} → {formato(siguiente)} | h = {formato(siguiente - x)}")
        estado = paso_rk(ecuaciones, x, siguiente, estado, metodo, mostrar)
        historial.append({"paso": i, "x": siguiente, "h": siguiente - x, "y": estado})
    if mostrar_pasos and pasos_visibles is not None and pasos_visibles < len(xs) - 1:
        print(f"\nLos {len(xs) - 1 - pasos_visibles} pasos restantes aparecen en la tabla.")

    for fila in historial:
        errores = []
        for nombre, y, ref in zip(nombres, fila["y"], referencias):
            if callable(ref):
                exacto = evaluar_real(ref, (fila["x"],), f"{nombre} exacta")
            else:
                exacto = ref if fila is historial[-1] else None
            errores.append(calcular_errores(y, exacto))
        fila["errores"] = tuple(errores)
    if mostrar_pasos:
        mostrar_solucion(historial, nombres)

    final = historial[-1]
    return {"metodo": metodo.nombre, "orden_metodo": metodo.orden, "pasos": final["paso"],
            "x": final["x"], "y": final["y"], "errores": final["errores"], "historial": historial}


def resolver_edo(f: Ecuacion, x0: float, y0: float, xf: float, *, exacta: Referencia = None, **opciones) -> dict:
    """Resuelve y'=f(x,y) con condición y(x0)=y0."""
    resultado = resolver_sistema((f,), x0, (y0,), xf, referencias=(exacta,), nombres=("y",), **opciones)
    resultado["y"] = resultado["y"][0]
    resultado.update(resultado.pop("errores")[0])
    for fila in resultado["historial"]:
        fila["y"] = fila["y"][0]
        fila.update(fila.pop("errores")[0])
    return resultado


def nombres_derivadas(orden: int) -> tuple[str, ...]:
    return ("y", "dy", *(f"d{i}y" for i in range(2, orden)))


def resolver_orden_superior(
    ecuacion: Ecuacion, x0: float, iniciales: Sequence[float], xf: float, *,
    mostrar_pasos: bool = True, **opciones,
) -> dict:
    """Reduce y^(m)=F(x,y,y',...,y^(m-1)) a un sistema de m ecuaciones."""
    orden = entero(len(iniciales), "Orden de la EDO", 2)
    nombres = nombres_derivadas(orden)
    ecuaciones = [lambda x, *y, indice=i: y[indice] for i in range(1, orden)]
    ecuaciones.append(ecuacion)
    if mostrar_pasos:
        print("\nREDUCCIÓN A UN SISTEMA DE PRIMER ORDEN")
        for nombre, derivada in zip(nombres, nombres[1:]):
            print(f"  d({nombre})/dx = {derivada}")
        print(f"  d({nombres[-1]})/dx = F(x, {', '.join(nombres)})")
    return resolver_sistema(ecuaciones, x0, iniciales, xf, nombres=nombres,
                            mostrar_pasos=mostrar_pasos, **opciones)


def leer_metodo(clave: str | None) -> MetodoRK:
    if clave is None:
        claves = ("euler", "heun", "medio", "rk2", "rk4")
        opcion = elegir("Método [1=Euler, 2=Heun, 3=punto medio, 4=RK2, 5=RK4, Enter=5] > ",
                        ("1", "2", "3", "4", "5"), "5")
        clave = claves[int(opcion) - 1]
    if clave == "heun":
        correcciones = leer_entero("Correcciones de Heun por paso [Enter=1] > ", defecto=1)
        return metodo_heun(correcciones)
    if clave == "rk2":
        opcion = elegir("RK2 [1=Heun, 2=punto medio, 3=Ralston, 4=c2 personalizado, Enter=1] > ",
                        ("1", "2", "3", "4"), "1")
        c2 = (1.0, 0.5, 2 / 3)[int(opcion) - 1] if opcion != "4" else leer_numero("c2 distinto de cero = ")
        return metodo_rk2(c2)
    if clave == "rk4":
        opcion = elegir("RK4 [1=clásico, 2=regla de 3/8, Enter=1] > ", ("1", "2"), "1")
        return metodo_rk4("clasico" if opcion == "1" else "3/8")
    return {"euler": EULER, "medio": PUNTO_MEDIO}[clave]


def leer_ecuacion(mensaje: str, nombres: tuple[str, ...]) -> Ecuacion:
    expresion = leer_expresion(mensaje, ("x", "t", *nombres))
    return lambda x, *estado: expresion(x, x, *estado)


def leer_referencias(nombres: tuple[str, ...], xf: float) -> tuple[Referencia, ...]:
    modo = elegir("Referencia exacta [0=omitir, 1=valor final, 2=fórmula, Enter=0] > ", ("0", "1", "2"), "0")
    if modo == "0":
        return (None,) * len(nombres)
    referencias = []
    for nombre in nombres:
        if modo == "1":
            expresion = leer_expresion(f"{nombre} exacta en x = {formato(xf)} [Enter=omitir] > ",
                                       ("x", "t"), opcional=True)
            referencias.append(evaluar_real(expresion, (xf, xf), f"{nombre} exacta") if expresion else None)
        else:
            expresion = leer_expresion(f"{nombre} exacta en función de x [Enter=omitir] > ",
                                       ("x", "t"), opcional=True)
            referencias.append((lambda x, f=expresion: f(x, x)) if expresion else None)
    return tuple(referencias)


def consola_edo(titulo: str, clave: str | None = None, *, sistema: bool = False, superior: bool = False) -> None:
    print(f"=== {titulo} ===")
    try:
        if superior:
            orden = leer_entero("Orden de la ecuación (mínimo 2) [Enter=2] > ", minimo=2, defecto=2)
            nombres = nombres_derivadas(orden)
        elif sistema:
            dimension = leer_entero("Cantidad de ecuaciones (mínimo 2) [Enter=2] > ", minimo=2, defecto=2)
            nombres = tuple(f"y{i}" for i in range(1, dimension + 1))
        else:
            nombres = ("y",)
        print(f"Variables disponibles  x (o t), {', '.join(nombres)}.")
        print("Use ^ o **, multiplicación explícita y punto decimal. Funciones como sen, exp y sqrt.")
        if superior:
            ecuaciones = (leer_ecuacion(f"y^({orden}) = ", nombres),)
        else:
            ecuaciones = tuple(leer_ecuacion(f"d({nombre})/dx = ", nombres) for nombre in nombres)

        x0 = leer_numero("x inicial = ")
        iniciales = tuple(leer_numero(f"{nombre} inicial = ") for nombre in nombres)
        xf = leer_numero("x final = ")
        modo = elegir("Malla [1=cantidad de pasos, 2=tamaño de paso, Enter=1] > ", ("1", "2"), "1")
        n = leer_entero("Cantidad de pasos n [Enter=10] > ", defecto=10) if modo == "1" else None
        h = leer_numero("Tamaño de paso positivo |h| = ") if modo == "2" else None
        metodo = leer_metodo(clave)
        detalle = leer_entero("Pasos a desarrollar [-1=todos, 0=solo tabla, Enter=3] > ", minimo=-1, defecto=3)
        referencias = leer_referencias(nombres, xf)
        opciones = dict(metodo=metodo, n=n, h=h, pasos_visibles=None if detalle == -1 else detalle)
        if superior:
            resolver_orden_superior(ecuaciones[0], x0, iniciales, xf, referencias=referencias, **opciones)
        elif sistema:
            resolver_sistema(ecuaciones, x0, iniciales, xf, referencias=referencias, nombres=nombres, **opciones)
        else:
            resolver_edo(ecuaciones[0], x0, iniciales[0], xf, exacta=referencias[0], **opciones)
    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")
    except (ValueError, ArithmeticError) as error:
        print(f"\nNo se pudo completar la resolución de la EDO. {error}")


def consola_edo_con_solucion(titulo: str, clave: str) -> None:
    """Resuelve usando y'(x) y compara con una solución explícita y(x)."""
    print(f"=== {titulo} (SOLUCIÓN CONOCIDA) ===")
    try:
        solucion = leer_expresion("Solución conocida y(x) = ", ("x", "t"))
        derivada = leer_expresion("Derivada y'(x) = ", ("x", "t"))
        assert solucion is not None and derivada is not None
        x0 = leer_numero("x inicial = ")
        xf = leer_numero("x final = ")

        exacta = lambda x: solucion(x, x)
        y0 = evaluar_real(exacta, (x0,), "y exacta")
        print(f"Condición inicial calculada: y({x0:g}) = {y0:g}")

        def ecuacion(x: float, _y: float) -> float:
            return derivada(x, x)

        modo_malla = elegir(
            "Malla [1=cantidad de pasos, 2=tamaño de paso, Enter=1] > ",
            ("1", "2"),
            "1",
        )
        n = leer_entero("Cantidad de pasos n [Enter=10] > ", defecto=10) if modo_malla == "1" else None
        h = leer_numero("Tamaño de paso positivo |h| = ") if modo_malla == "2" else None
        metodo = leer_metodo(clave)
        detalle = leer_entero("Pasos a desarrollar [-1=todos, 0=solo tabla, Enter=3] > ", minimo=-1, defecto=3)
        resolver_edo(
            ecuacion,
            x0,
            y0,
            xf,
            exacta=exacta,
            metodo=metodo,
            n=n,
            h=h,
            pasos_visibles=None if detalle == -1 else detalle,
        )
    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")
    except (ValueError, ArithmeticError) as error:
        print(f"\nNo se pudo completar la resolución de la EDO. {error}")


def consola_edo_metodo(titulo: str, clave: str) -> None:
    """Ofrece entrada de ecuación diferencial o una solución explícita conocida."""
    try:
        entrada = elegir(
            "Entrada [1=ecuación y' = f(x,y), 2=solución conocida y(x), Enter=1] > ",
            ("1", "2"),
            "1",
        )
    except (EOFError, KeyboardInterrupt):
        print("\nPrograma finalizado.")
        return
    if entrada == "2":
        print("Ingrese y(x) y su derivada y'(x), ambas en función de x (o t).")
        consola_edo_con_solucion(titulo, clave)
    else:
        consola_edo(titulo, clave)
