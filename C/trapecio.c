#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x; }

int main(void)
{
    double a = leer_real("Limite inferior a: "), b = leer_real("Limite superior b: ");
    int n = leer_entero("Cantidad de subintervalos: ", 1, 1000000), i;
    double h = (b - a) / n, suma = (f(a) + f(b)) / 2.0;
    for (i = 1; i < n; ++i) suma += f(a + i * h);
    printf("Integral aproximada = %.12g\n", h * suma);
    return EXIT_SUCCESS;
}
