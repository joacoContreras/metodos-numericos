#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x * x - x - 2.0; }

int main(void)
{
    double x0 = leer_real("Primer valor x0: ");
    double x1 = leer_real("Segundo valor x1: ");
    double tol = leer_tolerancia();
    int max_iter = leer_entero("Maximo de iteraciones: ", 1, 1000000), i;

    for (i = 1; i <= max_iter; ++i) {
        double f0 = f(x0), f1 = f(x1), x2;
        if (fabs(f1 - f0) < 1e-14) {
            fprintf(stderr, "Error: denominador nulo en la secante.\n");
            return EXIT_FAILURE;
        }
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0);
        printf("%5d\tx = %.12g\tf(x) = %.4e\n", i, x2, f(x2));
        if (fabs(x2 - x1) <= tol || fabs(f(x2)) <= tol) {
            x1 = x2;
            break;
        }
        x0 = x1;
        x1 = x2;
    }
    printf("Aproximacion de la raiz: %.12g\n", x1);
    if (i > max_iter) printf("Se alcanzo el maximo de iteraciones.\n");
    return EXIT_SUCCESS;
}
