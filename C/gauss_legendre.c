#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x; }

static void legendre(int n, double x, double *pn, double *dpn)
{
    int k;
    double p0 = 1.0, p1 = x, d0 = 0.0, d1 = 1.0;
    if (n == 0) { *pn = p0; *dpn = d0; return; }
    for (k = 2; k <= n; ++k) {
        double p = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
        double d = ((2.0 * k - 1.0) * (p1 + x * d1) - (k - 1.0) * d0) / k;
        p0 = p1; p1 = p; d0 = d1; d1 = d;
    }
    *pn = p1; *dpn = d1;
}

int main(void)
{
    double a = leer_real("Limite inferior a: "), b = leer_real("Limite superior b: ");
    int n = leer_entero("Cantidad de nodos (1 a 50): ", 1, 50);
    int paneles = leer_entero("Cantidad de paneles: ", 1, 100000);
    double total = 0.0, ancho = (b - a) / paneles;
    int panel, i;
    for (panel = 0; panel < paneles; ++panel) {
        double izq = a + panel * ancho, der = (panel == paneles - 1) ? b : izq + ancho;
        double centro = (izq + der) / 2.0, radio = (der - izq) / 2.0, suma = 0.0;
        for (i = 1; i <= (n + 1) / 2; ++i) {
            double z = cos(3.14159265358979323846 * (i - 0.25) / (n + 0.5));
            int iter;
            for (iter = 0; iter < 100; ++iter) {
                double pn, dpn, siguiente;
                legendre(n, z, &pn, &dpn);
                siguiente = z - pn / dpn;
                if (fabs(siguiente - z) < 1e-14) { z = siguiente; break; }
                z = siguiente;
            }
            {
                double pn, dpn, peso;
                legendre(n, z, &pn, &dpn);
                peso = 2.0 / ((1.0 - z * z) * dpn * dpn);
                suma += peso * (f(centro - radio * z) + (z == 0.0 ? 0.0 : f(centro + radio * z)));
            }
        }
        total += radio * suma;
    }
    printf("Integral aproximada = %.12g\n", total);
    return EXIT_SUCCESS;
}
