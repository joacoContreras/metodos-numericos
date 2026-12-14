#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x * x * x; }

int main(void)
{
    double x = leer_real("Punto x: "), h = leer_real("Paso h (distinto de cero): ");
    int orden = leer_entero("Orden de derivada (1 o 2): ", 1, 2);
    if (h == 0.0) {
        fprintf(stderr, "Error: el paso h no puede ser cero.\n");
        return EXIT_FAILURE;
    }
    if (orden == 1) {
        double d2 = (f(x - h) - 8.0 * f(x - h / 2.0)
                    + 8.0 * f(x + h / 2.0) - f(x + h)) / (6.0 * h);
        printf("Primera derivada centrada (4 puntos) = %.12g\n", d2);
    } else {
        double d2 = (-f(x + h) + 16.0 * f(x + h / 2.0) - 30.0 * f(x)
                    + 16.0 * f(x - h / 2.0) - f(x - h)) / (3.0 * h * h);
        printf("Segunda derivada centrada = %.12g\n", d2);
    }
    return EXIT_SUCCESS;
}
