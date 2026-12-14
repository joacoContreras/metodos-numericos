#include "comun.h"

/* Edite f(x,y) para representar y' = f(x,y). */
static double f(double x, double y) { (void)x; return y; }

int main(void)
{
    double x = leer_real("x inicial: "), y = leer_real("y inicial: ");
    double xf = leer_real("x final: ");
    int n = leer_entero("Cantidad de pasos: ", 1, 1000000), i;
    double h = (xf - x) / n;
    printf(" paso\t x\t\t y\n%5d\t%.10g\t%.10g\n", 0, x, y);
    for (i = 1; i <= n; ++i) {
        double k1 = f(x, y);
        double k2 = f(x + h / 2.0, y + h * k1 / 2.0);
        double k3 = f(x + h / 2.0, y + h * k2 / 2.0);
        double k4 = f(x + h, y + h * k3);
        y += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        x = (i == n) ? xf : x + h;
        printf("%5d\t%.10g\t%.10g\n", i, x, y);
    }
    return EXIT_SUCCESS;
}
