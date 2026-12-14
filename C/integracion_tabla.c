#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de subintervalos (maximo 100): ", 1, MAX_N - 1);
    double x[MAX_N], y[MAX_N], trapecio, simpson = 0.0, h;
    int i;
    for (i = 0; i <= n; ++i) {
        printf("Nodo %d\n", i);
        x[i] = leer_real("  x = ");
        y[i] = leer_real("  f(x) = ");
        if (i > 0) {
            double paso = x[i] - x[i - 1];
            if (paso <= 0.0) {
                fprintf(stderr, "Error: las x deben estar en orden creciente.\n");
                return EXIT_FAILURE;
            }
            if (i == 1) h = paso;
            else if (fabs(paso - h) > 1e-10 * fmax(1.0, fabs(h))) {
                fprintf(stderr, "Error: se requiere una tabla equiespaciada.\n");
                return EXIT_FAILURE;
            }
        }
    }
    trapecio = (x[n] - x[0]) * (y[0] + y[n]) / 2.0;
    for (i = 1; i < n; ++i) trapecio += (x[n] - x[0]) * y[i];
    trapecio /= n;
    if (n % 2 == 0) {
        simpson = y[0] + y[n];
        for (i = 1; i < n; ++i) simpson += (i % 2 ? 4.0 : 2.0) * y[i];
        simpson *= h / 3.0;
        printf("Simpson 1/3 compuesto = %.12g\n", simpson);
    } else {
        printf("Simpson 1/3 requiere una cantidad par de subintervalos; no se calculo.\n");
    }
    printf("Trapecio compuesto = %.12g\n", trapecio);
    return EXIT_SUCCESS;
}
