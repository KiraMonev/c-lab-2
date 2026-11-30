#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include "timer.h"

int N = 0;
int LD = 0;
double h = 0.0;

#define C_BOUND 1.0
#define IDX(i, j) ((i) * LD + (j))

double exact_u(double x, double y) {
    return C_BOUND + sin(M_PI * x) * sin(M_PI * y);
}

double rhs_f(double x, double y) {
    return -2.0 * M_PI * M_PI * sin(M_PI * x) * sin(M_PI * y);
}

void init_grid(double* u, double* f) {
    for (int i = 0; i < LD; i++) {
        for (int j = 0; j < LD; j++) {
            double x = i * h;
            double y = j * h;
            f[IDX(i, j)] = rhs_f(x, y);

            if (i == 0 || j == 0 || i == LD - 1 || j == LD - 1) {
                u[IDX(i, j)] = C_BOUND;
            } else {
                u[IDX(i, j)] = 0.0;
            }
        }
    }
}

double process_block(double* u, const double* f, int i0, int i1, int j0, int j1) {
    double dmax = 0.0;

    for (int i = i0; i <= i1; i++) {
        for (int j = j0; j <= j1; j++) {
            double old = u[IDX(i, j)];
            double val = 0.25 * (u[IDX(i - 1, j)] + u[IDX(i + 1, j)] +
                                 u[IDX(i, j - 1)] + u[IDX(i, j + 1)] -
                                 h * h * f[IDX(i, j)]);
            u[IDX(i, j)] = val;

            double d = fabs(val - old);
            if (d > dmax) {
                dmax = d;
            }
        }
    }

    return dmax;
}

int solve_sequential(double* u, const double* f, double eps, int max_iter, double* last_dmax) {
    int iter = 0;
    double dmax;

    do {
        dmax = process_block(u, f, 1, N, 1, N);
        iter++;
    } while (dmax >= eps && iter < max_iter);

    *last_dmax = dmax;
    return iter;
}

int solve_wavefront(double* u, const double* f, int block, double eps, int max_iter,
                    int nthreads, double* last_dmax) {
    int nb = (N + block - 1) / block;
    int iter = 0;
    int done = 0;
    double dmax = 0.0;

    #pragma omp parallel num_threads(nthreads)
    {
        while (!done) {
            #pragma omp single
            dmax = 0.0;

            for (int d = 0; d <= 2 * nb - 2; d++) {
                int lo = (d - nb + 1 > 0) ? d - nb + 1 : 0;
                int hi = (d < nb - 1) ? d : nb - 1;

                #pragma omp for schedule(static) reduction(max:dmax)
                for (int bi = lo; bi <= hi; bi++) {
                    int bj = d - bi;

                    int i0 = bi * block + 1;
                    int i1 = (bi + 1) * block;
                    int j0 = bj * block + 1;
                    int j1 = (bj + 1) * block;
                    if (i1 > N) i1 = N;
                    if (j1 > N) j1 = N;

                    double local = process_block(u, f, i0, i1, j0, j1);
                    if (local > dmax) {
                        dmax = local;
                    }
                }
            }

            #pragma omp single
            {
                iter++;
                if (dmax < eps || iter >= max_iter) {
                    done = 1;
                }
            }
        }
    }

    *last_dmax = dmax;
    return iter;
}

double error_vs_exact(const double* u) {
    double err = 0.0;
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            double e = fabs(u[IDX(i, j)] - exact_u(i * h, j * h));
            if (e > err) {
                err = e;
            }
        }
    }
    return err;
}

double max_diff(const double* a, const double* b) {
    double diff = 0.0;
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= N; j++) {
            double e = fabs(a[IDX(i, j)] - b[IDX(i, j)]);
            if (e > diff) {
                diff = e;
            }
        }
    }
    return diff;
}

int main(int argc, char* argv[]) {
    if (argc < 5 || argc > 7) {
        fprintf(stderr, "Использование: %s <N> <block_size> <eps> <nthreads> [max_iter] [check]\n", argv[0]);
        fprintf(stderr, "  check = 1: запустить последовательную версию для сравнения\n");
        return 1;
    }

    N = atoi(argv[1]);
    int block = atoi(argv[2]);
    double eps = atof(argv[3]);
    int nthreads = atoi(argv[4]);
    int max_iter = (argc >= 6) ? atoi(argv[5]) : 1000000;
    int check = (argc >= 7) ? atoi(argv[6]) : 0;

    if (N <= 0 || block <= 0 || eps <= 0.0 || nthreads <= 0 || max_iter <= 0) {
        fprintf(stderr, "Параметры должны быть положительными.\n");
        return 1;
    }

    LD = N + 2;
    h = 1.0 / (N + 1);

    size_t size = (size_t)LD * LD;
    double* u = malloc(size * sizeof(double));
    double* f = malloc(size * sizeof(double));
    if (!u || !f) {
        fprintf(stderr, "Ошибка выделения памяти.\n");
        return 1;
    }
    init_grid(u, f);

    double start_time, finish_time;
    double last_dmax = 0.0;

    GET_TIME(start_time);
    int iters = solve_wavefront(u, f, block, eps, max_iter, nthreads, &last_dmax);
    GET_TIME(finish_time);
    double time_par = finish_time - start_time;

    double err = error_vs_exact(u);

    printf("N = %d, блок = %d, потоков = %d\n", N, block, nthreads);
    printf("Итераций: %d, последнее изменение: %.3e\n", iters, last_dmax);
    printf("Время вычислений: %.6f секунд\n", time_par);
    printf("Ошибка относительно точного решения: %.3e\n", err);

    if (check) {
        double* u_seq = malloc(size * sizeof(double));
        if (!u_seq) {
            fprintf(stderr, "Ошибка выделения памяти.\n");
            return 1;
        }
        init_grid(u_seq, f);

        GET_TIME(start_time);
        int iters_seq = solve_sequential(u_seq, f, eps, max_iter, &last_dmax);
        GET_TIME(finish_time);
        double time_seq = finish_time - start_time;

        printf("Последовательная версия: %d итераций, %.6f секунд\n", iters_seq, time_seq);
        printf("Ускорение относительно последовательной: %.3f\n", time_seq / time_par);
        printf("Максимальное различие решений: %.3e\n", max_diff(u, u_seq));

        free(u_seq);
    }

    FILE* fp = fopen("results_task3.csv", "a");
    if (!fp) {
        perror("Ошибка открытия файла .csv");
    } else {
        fseek(fp, 0, SEEK_END);
        if (ftell(fp) == 0) {
            fprintf(fp, "N,block,threads,iters,time,error\n");
        }
        fprintf(fp, "%d,%d,%d,%d,%.6f,%.3e\n", N, block, nthreads, iters, time_par, err);
        fclose(fp);
    }

    free(u);
    free(f);

    return 0;
}
