#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de ecuaciones/incognitas: ", 1, MAX_N);
    double a[MAX_N][MAX_N], b[MAX_N], x[MAX_N], nuevo[MAX_N];
    double tol = leer_tolerancia();
    int max_iter = leer_entero("Maximo de iteraciones: ", 1, 1000000), i, j, k;
    for (i = 0; i < n; ++i) {
        printf("Fila %d: coeficientes de x1..x%d y termino independiente\n", i + 1, n);
        for (j = 0; j < n; ++j) a[i][j] = leer_real("  coeficiente: ");
        b[i] = leer_real("  termino independiente: ");
    }
    for (i = 0; i < n; ++i) x[i] = leer_real("Valor inicial de cada x: ");
    for (i = 0; i < n; ++i)
        if (fabs(a[i][i]) < 1e-14) {
            fprintf(stderr, "Error: hay un cero en la diagonal principal.\n");
            return EXIT_FAILURE;
        }
    for (k = 1; k <= max_iter; ++k) {
        double error = 0.0;
        for (i = 0; i < n; ++i) {
            double suma = b[i];
            for (j = 0; j < n; ++j) if (j != i) suma -= a[i][j] * x[j];
            nuevo[i] = suma / a[i][i];
            if (fabs(nuevo[i] - x[i]) > error) error = fabs(nuevo[i] - x[i]);
        }
        for (i = 0; i < n; ++i) x[i] = nuevo[i];
        printf("Iteracion %d: error = %.4e\n", k, error);
        if (error <= tol) break;
    }
    for (i = 0; i < n; ++i) printf("x%d = %.12g\n", i + 1, x[i]);
    if (k > max_iter) printf("Se alcanzo el maximo de iteraciones.\n");
    return EXIT_SUCCESS;
}
