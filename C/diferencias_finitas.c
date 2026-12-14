#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x * x; }

int main(void)
{
    double x = leer_real("Punto x: "), h = leer_real("Paso h (distinto de cero): ");
    if (h == 0.0) {
        fprintf(stderr, "Error: el paso h no puede ser cero.\n");
        return EXIT_FAILURE;
    }
    printf("Primera derivada (centrada) = %.12g\n", (f(x + h) - f(x - h)) / (2.0 * h));
    printf("Segunda derivada (centrada) = %.12g\n", (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h));
    return EXIT_SUCCESS;
}
