#include "comun.h"

/* Edite f(x,y,v) para la ecuacion y'' = f(x,y,y'). */
static double f(double x, double y, double v) { (void)x; (void)y; return -v; }

int main(void)
{
    double x = leer_real("x inicial: "), y = leer_real("y inicial: ");
    double v = leer_real("Derivada inicial y'(x0): "), xf = leer_real("x final: ");
    int n = leer_entero("Cantidad de pasos: ", 1, 1000000), i;
    double h = (xf - x) / n;
    for (i = 1; i <= n; ++i) {
        double k1y = v, k1v = f(x, y, v);
        double k2y = v + h * k1v / 2.0;
        double k2v = f(x + h / 2.0, y + h * k1y / 2.0, v + h * k1v / 2.0);
        double k3y = v + h * k2v / 2.0;
        double k3v = f(x + h / 2.0, y + h * k2y / 2.0, v + h * k2v / 2.0);
        double k4y = v + h * k3v;
        double k4v = f(x + h, y + h * k3y, v + h * k3v);
        y += h * (k1y + 2.0 * k2y + 2.0 * k3y + k4y) / 6.0;
        v += h * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0;
        x = (i == n) ? xf : x + h;
        printf("%5d\tx=%.10g\ty=%.10g\ty'=%.10g\n", i, x, y, v);
    }
    return EXIT_SUCCESS;
}
