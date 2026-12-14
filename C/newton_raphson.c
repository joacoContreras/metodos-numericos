#include "comun.h"

/* Edite ambas funciones para el problema. */
static double f(double x) { return x * x * x - x - 2.0; }
static double df(double x) { return 3.0 * x * x - 1.0; }

int main(void)
{
    double x = leer_real("Aproximacion inicial x0: ");
    double tol = leer_tolerancia();
    int max_iter = leer_entero("Maximo de iteraciones: ", 1, 1000000), i;

    for (i = 1; i <= max_iter; ++i) {
        double derivada = df(x);
        double siguiente;
        if (fabs(derivada) < 1e-14) {
            fprintf(stderr, "Error: derivada nula o demasiado pequena.\n");
            return EXIT_FAILURE;
        }
        siguiente = x - f(x) / derivada;
        printf("%5d\tx = %.12g\tf(x) = %.4e\n", i, siguiente, f(siguiente));
        if (fabs(siguiente - x) <= tol || fabs(f(siguiente)) <= tol) {
            x = siguiente;
            break;
        }
        x = siguiente;
    }
    printf("Aproximacion de la raiz: %.12g\n", x);
    if (i > max_iter) printf("Se alcanzo el maximo de iteraciones.\n");
    return EXIT_SUCCESS;
}
