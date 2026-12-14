#ifndef METODOS_NUMERICOS_COMUN_H
#define METODOS_NUMERICOS_COMUN_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_N 100

static inline double leer_real(const char *mensaje)
{
    double valor;
    int resultado;
    for (;;) {
        printf("%s", mensaje);
        resultado = scanf("%lf", &valor);
        if (resultado == 1 && isfinite(valor)) {
            return valor;
        }
        if (resultado == EOF) {
            fprintf(stderr, "\nError: fin de entrada.\n");
            exit(EXIT_FAILURE);
        }
        fprintf(stderr, "Entrada invalida; ingrese un numero real finito.\n");
        {
            int caracter;
            while ((caracter = getchar()) != '\n' && caracter != EOF) {}
            if (caracter == EOF) exit(EXIT_FAILURE);
        }
    }
}

static inline int leer_entero(const char *mensaje, int minimo, int maximo)
{
    int valor;
    int resultado;
    for (;;) {
        printf("%s", mensaje);
        resultado = scanf("%d", &valor);
        if (resultado == 1 && valor >= minimo && valor <= maximo) {
            return valor;
        }
        if (resultado == EOF) {
            fprintf(stderr, "\nError: fin de entrada.\n");
            exit(EXIT_FAILURE);
        }
        fprintf(stderr, "Ingrese un entero entre %d y %d.\n", minimo, maximo);
        {
            int caracter;
            while ((caracter = getchar()) != '\n' && caracter != EOF) {}
            if (caracter == EOF) exit(EXIT_FAILURE);
        }
    }
}

static inline double leer_tolerancia(void)
{
    double tol;
    do {
        tol = leer_real("Tolerancia positiva: ");
        if (tol <= 0.0) {
            printf("La tolerancia debe ser mayor que cero.\n");
        }
    } while (tol <= 0.0);
    return tol;
}

#endif
