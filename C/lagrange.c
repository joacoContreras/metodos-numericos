#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 1, MAX_N);
    double x[MAX_N], y[MAX_N], evaluar, resultado = 0.0;
    int i, j;
    for (i = 0; i < n; ++i) {
        printf("Punto %d\n", i + 1);
        x[i] = leer_real("  x = ");
        y[i] = leer_real("  y = ");
    }
    evaluar = leer_real("Evaluar el polinomio en x = ");
    for (i = 0; i < n; ++i) {
        double termino = y[i];
        for (j = 0; j < n; ++j) {
            if (j == i) continue;
            if (x[i] == x[j]) {
                fprintf(stderr, "Error: los valores x deben ser distintos.\n");
                return EXIT_FAILURE;
            }
            termino *= (evaluar - x[j]) / (x[i] - x[j]);
        }
        resultado += termino;
    }
    printf("P(%g) = %.12g\n", evaluar, resultado);
    return EXIT_SUCCESS;
}
