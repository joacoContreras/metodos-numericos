#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de puntos (maximo 100): ", 2, MAX_N);
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    double x[MAX_N], y[MAX_N], pendiente, interseccion;
    int i;
    for (i = 0; i < n; ++i) {
        printf("Punto %d\n", i + 1);
        x[i] = leer_real("  x = ");
        y[i] = leer_real("  y = ");
        sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i];
    }
    if (n * sxx - sx * sx == 0.0) {
        fprintf(stderr, "Error: no se puede calcular la pendiente (todos los x coinciden).\n");
        return EXIT_FAILURE;
    }
    pendiente = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    interseccion = (sy - pendiente * sx) / n;
    printf("Modelo: y = %.12g + %.12g*x\n", interseccion, pendiente);
    for (i = 0; i < n; ++i)
        printf("Punto %d: observado=%.10g ajustado=%.10g\n",
               i + 1, y[i], interseccion + pendiente * x[i]);
    return EXIT_SUCCESS;
}
