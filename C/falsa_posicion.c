#include "comun.h"

/* Edite esta funcion para definir f(x). */
static double f(double x) { return x * x * x - x - 2.0; }

int main(void)
{
    double a = leer_real("Extremo a: "), b = leer_real("Extremo b: ");
    double tol = leer_tolerancia(), fa = f(a), fb = f(b), c = a, fc = fa;
    int max_iter = leer_entero("Maximo de iteraciones: ", 1, 1000000), i;

    if (fa * fb > 0.0) {
        fprintf(stderr, "Error: f(a) y f(b) deben tener signos opuestos.\n");
        return EXIT_FAILURE;
    }
    printf(" iteracion\t a\t\t b\t\t c\t\t f(c)\n");
    for (i = 1; i <= max_iter; ++i) {
        double anterior = c;
        double denominador = fb - fa;
        if (denominador == 0.0) {
            fprintf(stderr, "Error: division por cero en la iteracion.\n");
            return EXIT_FAILURE;
        }
        c = (a * fb - b * fa) / denominador;
        fc = f(c);
        printf("%5d\t%.10g\t%.10g\t%.10g\t%.4e\n", i, a, b, c, fc);
        if (fabs(fc) <= tol || (i > 1 && fabs(c - anterior) <= tol)) break;
        if (fa * fc < 0.0) {
            b = c;
            fb = fc;
        } else {
            a = c;
            fa = fc;
        }
    }
    printf("Aproximacion de la raiz: %.12g\n", c);
    if (i > max_iter) printf("Se alcanzo el maximo de iteraciones.\n");
    return EXIT_SUCCESS;
}
