#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 2, MAX_N);
    int grado = leer_entero("Grado del polinomio (menor que n): ", 1, n - 1);
    double x[MAX_N], y[MAX_N], a[MAX_N][MAX_N + 1], coef[MAX_N];
    int i, j, k, m = grado + 1;
    for (i = 0; i < n; ++i) {
        printf("Punto %d\n", i + 1);
        x[i] = leer_real("  x = ");
        y[i] = leer_real("  y = ");
    }
    for (i = 0; i < m; ++i) {
        for (j = 0; j < m; ++j) {
            a[i][j] = 0.0;
            for (k = 0; k < n; ++k) a[i][j] += pow(x[k], i + j);
        }
        a[i][m] = 0.0;
        for (k = 0; k < n; ++k) a[i][m] += y[k] * pow(x[k], i);
    }
    for (i = 0; i < m; ++i) {
        int p = i;
        for (k = i + 1; k < m; ++k) if (fabs(a[k][i]) > fabs(a[p][i])) p = k;
        if (fabs(a[p][i]) < 1e-14) {
            fprintf(stderr, "Error: sistema singular; revise los datos o el grado.\n");
            return EXIT_FAILURE;
        }
        for (j = i; j <= m; ++j) {
            double t = a[i][j]; a[i][j] = a[p][j]; a[p][j] = t;
        }
        for (k = i + 1; k < m; ++k) {
            double q = a[k][i] / a[i][i];
            for (j = i; j <= m; ++j) a[k][j] -= q * a[i][j];
        }
    }
    for (i = m - 1; i >= 0; --i) {
        double t = a[i][m];
        for (j = i + 1; j < m; ++j) t -= a[i][j] * coef[j];
        coef[i] = t / a[i][i];
    }
    printf("Coeficientes en orden ascendente de potencia:\n");
    for (i = 0; i < m; ++i) printf("a%d = %.12g\n", i, coef[i]);
    return EXIT_SUCCESS;
}
