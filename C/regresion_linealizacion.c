#include "comun.h"

/* Ajusta y = A*exp(B*x) mediante la transformacion ln(y) = ln(A) + B*x. */
int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 2, MAX_N);
    double sx = 0.0, sz = 0.0, sxx = 0.0, sxz = 0.0, A, B;
    int i;
    for (i = 0; i < n; ++i) {
        double x, y, z;
        printf("Punto %d\n", i + 1);
        x = leer_real("  x = ");
        y = leer_real("  y (positivo) = ");
        if (y <= 0.0) {
            fprintf(stderr, "Error: el modelo exponencial requiere y > 0.\n");
            return EXIT_FAILURE;
        }
        z = log(y);
        sx += x; sz += z; sxx += x * x; sxz += x * z;
    }
    if (n * sxx - sx * sx == 0.0) {
        fprintf(stderr, "Error: no se puede ajustar con todos los x iguales.\n");
        return EXIT_FAILURE;
    }
    B = (n * sxz - sx * sz) / (n * sxx - sx * sx);
    A = exp((sz - B * sx) / n);
    printf("Modelo: y = %.12g * exp(%.12g*x)\n", A, B);
    return EXIT_SUCCESS;
}
