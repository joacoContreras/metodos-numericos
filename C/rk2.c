#include "comun.h"

/* Edite f(x,y) para representar y' = f(x,y). */
static double f(double x, double y) { (void)x; return y; }

int main(void)
{
    double x = leer_real("x inicial: "), y = leer_real("y inicial: ");
    double xf = leer_real("x final: ");
    int n = leer_entero("Cantidad de pasos: ", 1, 1000000), i;
    double c2 = leer_real("Parametro c2 (distinto de cero; 1=Heun, 0.5=punto medio, 2/3=Ralston): ");
    double h = (xf - x) / n, b2, b1;
    if (c2 == 0.0) {
        fprintf(stderr, "Error: c2 no puede ser cero.\n");
        return EXIT_FAILURE;
    }
    b2 = 1.0 / (2.0 * c2);
    b1 = 1.0 - b2;
    for (i = 1; i <= n; ++i) {
        double k1 = f(x, y);
        double k2 = f(x + c2 * h, y + c2 * h * k1);
        y += h * (b1 * k1 + b2 * k2);
        x = (i == n) ? xf : x + h;
        printf("%5d\tx=%.10g\ty=%.10g\n", i, x, y);
    }
    return EXIT_SUCCESS;
}
