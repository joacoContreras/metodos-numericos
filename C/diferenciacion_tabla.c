#include "comun.h"

int main(void)
{
    int n = leer_entero("Cantidad de puntos (minimo 3): ", 3, MAX_N);
    double x[MAX_N], y[MAX_N];
    int i;
    for (i = 0; i < n; ++i) {
        printf("Punto %d\n", i + 1);
        x[i] = leer_real("  x = ");
        y[i] = leer_real("  f(x) = ");
        if (i > 0 && x[i] <= x[i - 1]) {
            fprintf(stderr, "Error: las x deben estar en orden creciente.\n");
            return EXIT_FAILURE;
        }
    }
    printf("Derivadas aproximadas (diferencias de 3 puntos):\n");
    for (i = 0; i < n; ++i) {
        double derivada;
        if (i == 0) {
            double h0 = x[1] - x[0], h1 = x[2] - x[1];
            derivada = -(2*h0+h1)/(h0*(h0+h1))*y[0]
                     + (h0+h1)/(h0*h1)*y[1] - h0/(h1*(h0+h1))*y[2];
        } else if (i == n - 1) {
            double h0 = x[n-1] - x[n-2], h1 = x[n-2] - x[n-3];
            derivada = (2*h0+h1)/(h0*(h0+h1))*y[n-1]
                     - (h0+h1)/(h0*h1)*y[n-2] + h0/(h1*(h0+h1))*y[n-3];
        } else {
            double h0 = x[i] - x[i-1], h1 = x[i+1] - x[i];
            derivada = -h1/(h0*(h0+h1))*y[i-1]
                     + (h1-h0)/(h0*h1)*y[i]
                     + h0/(h1*(h0+h1))*y[i+1];
        }
        printf("x=%.10g\tf'(x)~%.12g\n", x[i], derivada);
    }
    return EXIT_SUCCESS;
}
