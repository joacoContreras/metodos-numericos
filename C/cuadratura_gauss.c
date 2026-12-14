#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x; }

int main(void)
{
    double a = leer_real("Limite inferior a: "), b = leer_real("Limite superior b: ");
    double raiz = 1.0 / sqrt(3.0);
    double centro = (a + b) / 2.0, semilongitud = (b - a) / 2.0;
    double integral = semilongitud * (f(centro - semilongitud * raiz)
                                      + f(centro + semilongitud * raiz));
    printf("Gauss-Legendre de 2 puntos = %.12g\n", integral);
    return EXIT_SUCCESS;
}
