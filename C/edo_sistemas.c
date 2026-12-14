#include "comun.h"

/* Edite f1 y f2 para el sistema y1'=f1(x,y1,y2), y2'=f2(x,y1,y2). */
static double f1(double x, double y1, double y2) { (void)x; (void)y1; return y2; }
static double f2(double x, double y1, double y2) { (void)x; (void)y2; return -y1; }

int main(void)
{
    double x = leer_real("x inicial: "), y1 = leer_real("y1 inicial: ");
    double y2 = leer_real("y2 inicial: "), xf = leer_real("x final: ");
    int n = leer_entero("Cantidad de pasos: ", 1, 1000000), i;
    double h = (xf - x) / n;
    for (i = 1; i <= n; ++i) {
        double k11 = f1(x, y1, y2), k12 = f2(x, y1, y2);
        double k21 = f1(x+h/2, y1+h*k11/2, y2+h*k12/2);
        double k22 = f2(x+h/2, y1+h*k11/2, y2+h*k12/2);
        double k31 = f1(x+h/2, y1+h*k21/2, y2+h*k22/2);
        double k32 = f2(x+h/2, y1+h*k21/2, y2+h*k22/2);
        double k41 = f1(x+h, y1+h*k31, y2+h*k32);
        double k42 = f2(x+h, y1+h*k31, y2+h*k32);
        y1 += h * (k11 + 2*k21 + 2*k31 + k41) / 6.0;
        y2 += h * (k12 + 2*k22 + 2*k32 + k42) / 6.0;
        x = (i == n) ? xf : x + h;
        printf("%5d\tx=%.10g\ty1=%.10g\ty2=%.10g\n", i, x, y1, y2);
    }
    return EXIT_SUCCESS;
}
