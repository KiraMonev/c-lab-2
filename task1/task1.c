/*
 * Сборка: gcc -fopenmp task1.c -o task1
 * Запуск: ./task1 <потоки> <попытки>
 * Пример: ./task1 4 100000000
 */

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "timer.h"

double my_drand(unsigned* seed) {
    long long z = *seed;
    z = (z * 279470273) % 4294967291U;
    *seed = (unsigned) z;
    return (double) z / 4294967291.0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Использование: %s <количество_потоков> <количество_попыток>\n", argv[0]);
        return 1;
    }

    int thread_count = strtol(argv[1], NULL, 10);
    long long total_trials = strtoll(argv[2], NULL, 10);

    if (thread_count <= 0 || total_trials <= 0) {
        printf("Потоков должно быть > 0, попыток > 0\n");
        return 1;
    }

    long long hits = 0;
    double start, finish;

    GET_TIME(start);

    #pragma omp parallel num_threads(thread_count) default(none) shared(total_trials, hits)
    {
        int my_rank = omp_get_thread_num();
        unsigned seed = 100000 + my_rank;

        #pragma omp for reduction(+: hits)
        for (long long i = 0; i < total_trials; i++) {
            double x = -1.0 + 2.0 * my_drand(&seed);
            double y = -1.0 + 2.0 * my_drand(&seed);

            if (x * x + y * y <= 1.0) {
                hits++;
            }
        }
    }

    GET_TIME(finish);

    // hits / total_trials = pi / 4
    double pi = 4.0 * hits / total_trials;
    printf("pi = %.10f\n", pi);
    printf("Время: %f сек\n", finish - start);

    return 0;
}
