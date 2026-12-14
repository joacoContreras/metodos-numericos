#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 2, MAX_N);
    double x[MAX_N], y[MAX_N], h[MAX_N], alfa[MAX_N], l[MAX_N], mu[MAX_N];
    double z[MAX_N], c[MAX_N], b[MAX_N], d[MAX_N], xp;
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
    for (i = 0; i < n - 1; ++i) h[i] = x[i + 1] - x[i];
    alfa[0] = 0.0; l[0] = 1.0; mu[0] = 0.0; z[0] = 0.0;
    for (i = 1; i < n - 1; ++i) {
        alfa[i] = 3.0 * (y[i + 1] - y[i]) / h[i]
                - 3.0 * (y[i] - y[i - 1]) / h[i - 1];
        l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1];
        if (fabs(l[i]) < 1e-14) {
            fprintf(stderr, "Error: sistema singular al construir el spline.\n");
            return EXIT_FAILURE;
        }
        mu[i] = h[i] / l[i];
        z[i] = (alfa[i] - h[i - 1] * z[i - 1]) / l[i];
    }
    l[n - 1] = 1.0; z[n - 1] = 0.0; c[n - 1] = 0.0;
    for (i = n - 2; i >= 0; --i) {
        c[i] = z[i] - mu[i] * c[i + 1];
        b[i] = (y[i + 1] - y[i]) / h[i] - h[i] * (c[i + 1] + 2.0 * c[i]) / 3.0;
        d[i] = (c[i + 1] - c[i]) / (3.0 * h[i]);
    }
    xp = leer_real("Evaluar el spline en x = ");
    for (i = 0; i < n - 1; ++i)
        if (xp >= x[i] && xp <= x[i + 1]) { tramo = i; break; }
    if (tramo < 0) {
        fprintf(stderr, "Error: x debe pertenecer al intervalo de los nodos.\n");
        return EXIT_FAILURE;
    }
    {
        double dx = xp - x[tramo];
        printf("S(%g) = %.12g\n", xp,
               y[tramo] + b[tramo] * dx + c[tramo] * dx * dx + d[tramo] * dx * dx * dx);
    }
    return EXIT_SUCCESS;
}
