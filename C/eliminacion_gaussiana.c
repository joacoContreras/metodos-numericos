#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de ecuaciones/incognitas: ", 1, MAX_N);
    double a[MAX_N][MAX_N + 1], x[MAX_N];
    int i, j, k;
    for (i = 0; i < n; ++i) {
        printf("Fila %d: ingrese %d coeficientes y el termino independiente\n", i + 1, n);
        for (j = 0; j <= n; ++j) a[i][j] = leer_real("  valor: ");
    }
    for (k = 0; k < n; ++k) {
        int pivote = k;
        for (i = k + 1; i < n; ++i)
            if (fabs(a[i][k]) > fabs(a[pivote][k])) pivote = i;
        if (fabs(a[pivote][k]) < 1e-14) {
            fprintf(stderr, "Error: sistema singular o sin solucion unica.\n");
            return EXIT_FAILURE;
        }
        if (pivote != k)
            for (j = k; j <= n; ++j) {
                double temp = a[k][j]; a[k][j] = a[pivote][j]; a[pivote][j] = temp;
            }
        for (i = k + 1; i < n; ++i) {
            double factor = a[i][k] / a[k][k];
            for (j = k; j <= n; ++j) a[i][j] -= factor * a[k][j];
        }
    }
    for (i = n - 1; i >= 0; --i) {
        double suma = a[i][n];
        for (j = i + 1; j < n; ++j) suma -= a[i][j] * x[j];
        x[i] = suma / a[i][i];
    }
    for (i = 0; i < n; ++i) printf("x%d = %.12g\n", i + 1, x[i]);
    return EXIT_SUCCESS;
}
