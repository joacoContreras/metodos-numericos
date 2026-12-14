#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 2, MAX_N);
    double x[MAX_N], y[MAX_N], c[MAX_N], xp;
    int i, tramo = -1;
    for (i = 0; i < n; ++i) {
        printf("Punto %d\n", i + 1);
        x[i] = leer_real("  x = ");
        y[i] = leer_real("  y = ");
        if (i > 0 && x[i] <= x[i - 1]) {
            fprintf(stderr, "Error: las x deben estar en orden creciente.\n");
            return EXIT_FAILURE;
        }
    }
    /* Condicion natural S''(x0)=0 y continuidad de la primera derivada. */
    c[0] = 0.0;
    for (i = 0; i < n - 1; ++i) {
        double h0 = x[i + 1] - x[i];
        double pendiente = (y[i + 1] - y[i]) / h0;
        if (i == n - 2) continue;
        {
            double h1 = x[i + 2] - x[i + 1];
            double pendiente_siguiente = (y[i + 2] - y[i + 1]) / h1;
            c[i + 1] = (pendiente_siguiente - pendiente + c[i] * h0) / h1;
        }
    }
    xp = leer_real("Evaluar el spline en x = ");
    for (i = 0; i < n - 1; ++i)
        if (xp >= x[i] && xp <= x[i + 1]) { tramo = i; break; }
    if (tramo < 0) {
        fprintf(stderr, "Error: x debe pertenecer al intervalo de los nodos.\n");
        return EXIT_FAILURE;
    }
    {
        double h = x[tramo + 1] - x[tramo];
        double b = (y[tramo + 1] - y[tramo]) / h - c[tramo] * h;
        double dx = xp - x[tramo];
        printf("S(%g) = %.12g\n", xp, y[tramo] + b * dx + c[tramo] * dx * dx);
    }
    return EXIT_SUCCESS;
}
