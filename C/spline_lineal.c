#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 2, MAX_N);
    double x[MAX_N], y[MAX_N], xp;
    int i, tramo = -1;
    for (i = 0; i < n; ++i) {
        printf("Punto %d\n", i + 1);
        x[i] = leer_real("  x = ");
        y[i] = leer_real("  y = ");
        if (i > 0 && x[i] <= x[i - 1]) {
            fprintf(stderr, "Error: ingrese las x en orden estrictamente creciente.\n");
            return EXIT_FAILURE;
        }
    }
    xp = leer_real("Evaluar el spline en x = ");
    for (i = 0; i < n - 1; ++i)
        if (xp >= x[i] && xp <= x[i + 1]) { tramo = i; break; }
    if (tramo < 0) {
        fprintf(stderr, "Error: x debe pertenecer al intervalo de los nodos.\n");
        return EXIT_FAILURE;
    }
    printf("S(%g) = %.12g\n", xp, y[tramo] +
           (y[tramo + 1] - y[tramo]) * (xp - x[tramo]) / (x[tramo + 1] - x[tramo]));
    return EXIT_SUCCESS;
}
