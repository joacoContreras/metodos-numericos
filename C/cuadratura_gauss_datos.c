#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x; }

int main(void)
{
    double a = leer_real("Limite inferior a: "), b = leer_real("Limite superior b: ");
    int n = leer_entero("Cantidad de nodos y pesos: ", 1, MAX_N), i;
    double t[MAX_N], w[MAX_N], centro = (a + b) / 2.0, radio = (b - a) / 2.0, suma = 0.0;
    printf("Ingrese nodos t_i y pesos w_i de la regla en [-1,1].\n");
    for (i = 0; i < n; ++i) {
        printf("Nodo %d\n", i + 1);
        t[i] = leer_real("  t = ");
        w[i] = leer_real("  w = ");
    }
    for (i = 0; i < n; ++i) suma += w[i] * f(centro + radio * t[i]);
    printf("Integral aproximada = %.12g\n", radio * suma);
    return EXIT_SUCCESS;
}
