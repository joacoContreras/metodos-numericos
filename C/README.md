# Métodos numéricos en C

Estos programas son versiones sencillas de los métodos del proyecto. Cada
archivo ejecutable tiene su propio `main`, solicita los datos numéricos por
consola y puede editarse para adaptarlo al ejercicio. No usan gráficos ni
dependencias externas; usan encabezados estándar de C y el archivo compartido
`comun.h`.

## Compilar y ejecutar

Desde esta carpeta, por ejemplo:

```sh
gcc biseccion.c -o biseccion -lm
./biseccion
```

En Windows con GCC:

```sh
gcc biseccion.c -o biseccion.exe -lm
biseccion.exe
```

Compila únicamente el archivo que quieras ejecutar: cada archivo tiene su
propio punto de entrada. `-lm` enlaza la biblioteca matemática estándar
necesaria para `pow`, `sin`, `cos`, etc.

## Archivos

| Archivo | Método |
|---|---|
| `biseccion.c` | Bisección |
| `falsa_posicion.c` | Falsa posición |
| `newton_raphson.c` | Newton-Raphson |
| `secante.c` | Secante |
| `punto_fijo.c` | Punto fijo |
| `eliminacion_gaussiana.c` | Eliminación gaussiana |
| `jacobi.c` | Jacobi |
| `gauss_seidel.c` | Gauss-Seidel |
| `trapecio.c` | Regla del trapecio compuesta |
| `simpson_13.c` | Regla de Simpson 1/3 compuesta |
| `integracion_tabla.c` | Trapecio y Simpson 1/3 a partir de una tabla equiespaciada |
| `cuadratura_gauss.c` | Cuadratura de Gauss-Legendre de 2 puntos |
| `cuadratura_gauss_datos.c` | Cuadratura con nodos y pesos ingresados |
| `gauss_legendre.c` | Gauss-Legendre con cantidad configurable de nodos y paneles |
| `lagrange.c` | Interpolación de Lagrange |
| `interpolacion_polinomial.c` | Interpolación polinomial |
| `diferencias_finitas.c` | Derivación numérica centrada |
| `diferenciacion_hacia_atras.c` | Diferencias hacia atrás |
| `diferenciacion_operadores.c` | Operadores hacia adelante, atrás y centrado |
| `diferenciacion_orden_superior.c` | Derivadas de primer y segundo orden |
| `diferenciacion_tabla.c` | Derivadas a partir de una tabla de datos |
| `regresion_lineal.c` | Regresión lineal por mínimos cuadrados |
| `regresion_polinomial.c` | Ajuste polinomial por mínimos cuadrados |
| `regresion_linealizacion.c` | Linealización del modelo exponencial |
| `minimos_cuadrados.c` | Ajuste del modelo potencial |
| `spline_lineal.c` | Interpolación con spline lineal |
| `spline_cuadratico.c` | Spline cuadrático con condición natural izquierda |
| `spline_cubico.c` | Spline cúbico natural |
| `spline_cubico_tabla.c` | Spline cúbico natural con datos tabulados |
| `euler.c` | EDO de primer orden, método de Euler |
| `heun.c` | EDO de primer orden, método de Heun |
| `punto_medio_edo.c` | EDO de primer orden, método del punto medio |
| `rk2.c` | Familia de métodos RK2 configurable |
| `rk4.c` | EDO de primer orden, Runge-Kutta de orden 4 |
| `edo_orden_superior.c` | EDO de segundo orden resuelta con RK4 |
| `edo_sistemas.c` | Sistema de dos EDO resuelto con RK4 |

En los métodos que necesitan una función, modifica la función `f` (y, cuando
corresponda, `df` o `g`) cerca del comienzo del archivo antes de compilar. Por
ejemplo, para resolver con `f(x) = x^3 - x - 2`, cambia su retorno por
`x*x*x - x - 2`. En los métodos de EDO, edita `f(x, y)` para definir `y'`.

Los programas reciben valores y parámetros, no expresiones algebraicas como
texto. Las expresiones de funciones se editan en el código fuente antes de
compilar. Los métodos iterativos piden tolerancia y máximo de iteraciones; las
integrales y derivadas solicitan los límites y la cantidad de subdivisiones.
Los programas de gráficos no se trasladaron porque se pidieron versiones sin
gráficos.

Son implementaciones básicas, no una réplica de cada opción avanzada de los
programas Python: la regresión linealizada usa el modelo exponencial, mínimos
cuadrados usa el modelo potencial, la EDO de orden superior cubre el caso de
segundo orden y el programa de sistemas de EDO trabaja con dos ecuaciones. El
spline cúbico usa condiciones naturales.
