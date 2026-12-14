#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x; }

int main(void)
{
    double a = leer_real("Limite inferior a: "), b = leer_real("Limite superior b: ");
    int n = leer_entero("Cantidad par de subintervalos: ", 2, 1000000), i;
    double h, suma;
    if (n % 2 != 0) {
        fprintf(stderr, "Error: Simpson 1/3 requiere una cantidad par de subintervalos.\n");
        return EXIT_FAILURE;
    }
    h = (b - a) / n;
    suma = f(a) + f(b);
    for (i = 1; i < n; ++i) suma += (i % 2 ? 4.0 : 2.0) * f(a + i * h);
    printf("Integral aproximada = %.12g\n", h * suma / 3.0);
    return EXIT_SUCCESS;
}
