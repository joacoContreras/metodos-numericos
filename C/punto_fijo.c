#include "comun.h"

/* Edite g(x); la funcion de ejemplo converge cerca de la raiz de x^3-x-2=0. */
static double g(double x) { return pow(x + 2.0, 1.0 / 3.0); }

int main(void)
{
    double x = leer_real("Valor inicial x0: ");
    double tol = leer_tolerancia();
    int max_iter = leer_entero("Maximo de iteraciones: ", 1, 1000000), i;
    for (i = 1; i <= max_iter; ++i) {
        double siguiente = g(x);
        printf("%5d\tx = %.12g\terror = %.4e\n", i, siguiente, fabs(siguiente - x));
        if (fabs(siguiente - x) <= tol) {
            x = siguiente;
            break;
        }
        x = siguiente;
    }
    printf("Punto fijo aproximado: %.12g\n", x);
    if (i > max_iter) printf("Se alcanzo el maximo de iteraciones.\n");
    return EXIT_SUCCESS;
}
