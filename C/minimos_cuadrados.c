#include "comun.h"

/* Ajusta y = A*x^B; se requieren datos x > 0 e y > 0. */
int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 2, MAX_N);
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, A, B;
    int i;
    for (i = 0; i < n; ++i) {
        double x, y, lx, ly;
        printf("Punto %d\n", i + 1);
        x = leer_real("  x (positivo) = ");
        y = leer_real("  y (positivo) = ");
        if (x <= 0.0 || y <= 0.0) {
            fprintf(stderr, "Error: el modelo potencial requiere x > 0 e y > 0.\n");
            return EXIT_FAILURE;
        }
        lx = log(x); ly = log(y);
        sx += lx; sy += ly; sxx += lx * lx; sxy += lx * ly;
    }
    if (n * sxx - sx * sx == 0.0) {
        fprintf(stderr, "Error: no se puede ajustar con todos los x iguales.\n");
        return EXIT_FAILURE;
    }
    B = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    A = exp((sy - B * sx) / n);
    printf("Modelo: y = %.12g * x^%.12g\n", A, B);
    return EXIT_SUCCESS;
}
