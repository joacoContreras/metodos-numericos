#include "comun.h"

/* El polinomio interpolante se evalua con la formula de Lagrange. */
int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 1, MAX_N);
    double x[MAX_N], y[MAX_N], xp, suma = 0.0;
    int i, j;
    for (i = 0; i < n; ++i) {
        printf("Punto %d\n", i + 1);
        x[i] = leer_real("  x = ");
        y[i] = leer_real("  y = ");
    }
    xp = leer_real("Evaluar el polinomio en x = ");
    for (i = 0; i < n; ++i) {
        double base = 1.0;
        for (j = 0; j < n; ++j) if (j != i) {
            if (x[i] == x[j]) {
                fprintf(stderr, "Error: los valores x deben ser distintos.\n");
                return EXIT_FAILURE;
            }
            base *= (xp - x[j]) / (x[i] - x[j]);
        }
        suma += y[i] * base;
    }
    printf("P(%g) = %.12g\n", xp, suma);
    return EXIT_SUCCESS;
}
