#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x * x - x - 2.0; }

int main(void)
{
    double a = leer_real("Extremo a: ");
    double b = leer_real("Extremo b: ");
    double tol = leer_tolerancia();
    int max_iter = leer_entero("Maximo de iteraciones: ", 1, 1000000);
    double fa = f(a), fb = f(b), m = 0.0, fm = 0.0;
    int i;

    if (fa * fb > 0.0) {
        fprintf(stderr, "Error: f(a) y f(b) deben tener signos opuestos.\n");
        return EXIT_FAILURE;
    }
    printf(" iteracion\t a\t\t b\t\t m\t\t f(m)\n");
    for (i = 1; i <= max_iter; ++i) {
        m = (a + b) / 2.0;
        fm = f(m);
        printf("%5d\t%.10g\t%.10g\t%.10g\t%.4e\n", i, a, b, m, fm);
        if (fabs(fm) <= tol || fabs(b - a) / 2.0 <= tol) break;
        if (fa * fm < 0.0) {
            b = m;
            fb = fm;
        } else {
            a = m;
            fa = fm;
        }
    }
    printf("Aproximacion de la raiz: %.12g\n", m);
    if (i > max_iter) printf("Se alcanzo el maximo de iteraciones.\n");
    return EXIT_SUCCESS;
}
