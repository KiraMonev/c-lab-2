#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>
#include "timer.h"

#define GEN_MCG59 0
#define GEN_SOBOL 1

#define MCG59_A 302875106592253ULL
#define MCG59_MASK ((1ULL << 59) - 1)

double S0 = 100.0;
double K = 100.0;
double R = 0.05;
double SIGMA = 0.2;
double T = 1.0;

double drift = 0.0;
double vol = 0.0;


double norm_cdf(double x) {
    return 0.5 * erfc(-x * M_SQRT1_2);
}

double black_scholes(void) {
    double d1 = (log(S0 / K) + (R + 0.5 * SIGMA * SIGMA) * T) / (SIGMA * sqrt(T));
    double d2 = d1 - SIGMA * sqrt(T);
    return S0 * norm_cdf(d1) - K * exp(-R * T) * norm_cdf(d2);
}

double inv_norm_cdf(double p) {
    int negate = 0;
    if (p > 0.5) {
        p = 1.0 - p;
        negate = 1;
    }

    double z = 0.0;
    for (int iter = 0; iter < 100; iter++) {
        double pdf = exp(-0.5 * z * z) / sqrt(2.0 * M_PI);
        double dz = (norm_cdf(z) - p) / pdf;
        z -= dz;
        if (fabs(dz) < 1e-14 * (1.0 + fabs(z))) {
            break;
        }
    }

    return negate ? -z : z;
}

static inline double payoff(double z) {
    double st = S0 * exp(drift + vol * z);
    return (st > K) ? st - K : 0.0;
}

uint64_t mcg59_skip(uint64_t k) {
    uint64_t result = 1;
    uint64_t base = MCG59_A;

    while (k > 0) {
        if (k & 1) {
            result = (result * base) & MCG59_MASK;
        }
        base = (base * base) & MCG59_MASK;
        k >>= 1;
    }

    return result;
}

uint32_t sobol_at(uint64_t n) {
    uint64_t gray = n ^ (n >> 1);
    uint32_t x = 0;

    for (int k = 0; k < 32; k++) {
        if ((gray >> k) & 1) {
            x ^= 1u << (31 - k);
        }
    }

    return x;
}

double mc_price(long long n, int nthreads, int gen, long long offset, double* std_err) {
    double sum = 0.0;
    double sum2 = 0.0;

    #pragma omp parallel num_threads(nthreads) reduction(+:sum, sum2)
    {
        int tid = omp_get_thread_num();
        int nt = omp_get_num_threads();

        long long chunk = n / nt;
        long long rem = n % nt;
        long long lo = tid * chunk + (tid < rem ? tid : rem);
        long long len = chunk + (tid < rem ? 1 : 0);

        if (gen == GEN_MCG59) {
            uint64_t x = mcg59_skip((uint64_t)(offset + lo));

            for (long long i = 0; i < len; i++) {
                x = (MCG59_A * x) & MCG59_MASK;
                double u = ((double)(x >> 6) + 0.5) * 0x1p-53;
                double p = payoff(inv_norm_cdf(u));
                sum += p;
                sum2 += p * p;
            }
        } 
	else {
            uint64_t num = (uint64_t)lo + 1;
            uint32_t x = sobol_at(num);

            for (long long i = 0; i < len; i++) {
                double u = (double)x * 0x1p-32;
                double p = payoff(inv_norm_cdf(u));
                sum += p;
                sum2 += p * p;

                x ^= 1u << (31 - __builtin_ctzll(~num));
                num++;
            }
        }
    }

    double disc = exp(-R * T);
    double mean = sum / n;
    double var = sum2 / n - mean * mean;
    if (var < 0.0) var = 0.0;

    *std_err = disc * sqrt(var / n);
    return disc * mean;
}

int main(int argc, char* argv[]) {
    if (argc != 4 && argc != 5 && argc != 10) {
        fprintf(stderr, "Использование: %s <N> <nthreads> <generator> [nruns] [S0 K r sigma T]\n", argv[0]);
        fprintf(stderr, "generator: 0 -- MCG59, 1 -- Соболь\n");
        fprintf(stderr, "nruns: число запусков (для MCG59 -- независимые участки последовательности,\n");
        fprintf(stderr, "для Соболя -- повторы для замера времени), по умолчанию 1\n");
        fprintf(stderr, "S0 K r sigma T: параметры модели (по умолчанию 100 100 0.05 0.2 1)\n");
        return 1;
    }

    long long n = atoll(argv[1]);
    int nthreads = atoi(argv[2]);
    int gen = atoi(argv[3]);
    int nruns = (argc >= 5) ? atoi(argv[4]) : 1;

    if (argc == 10) {
        S0 = atof(argv[5]);
        K = atof(argv[6]);
        R = atof(argv[7]);
        SIGMA = atof(argv[8]);
        T = atof(argv[9]);
    }

    if (n <= 0 || nthreads <= 0 || nruns <= 0 || (gen != GEN_MCG59 && gen != GEN_SOBOL)) {
        fprintf(stderr, "Неверные параметры.\n");
        return 1;
    }
    if (S0 <= 0.0 || K <= 0.0 || SIGMA <= 0.0 || T <= 0.0) {
        fprintf(stderr, "S0, K, sigma и T должны быть положительными.\n");
        return 1;
    }
    if (gen == GEN_SOBOL && n >= (1LL << 32) - 2) {
        fprintf(stderr, "Для генератора Соболя (32 бита) N должно быть меньше 2^32.\n");
        return 1;
    }

    drift = (R - 0.5 * SIGMA * SIGMA) * T;
    vol = SIGMA * sqrt(T);

    double exact = black_scholes();

    double sum_err2 = 0.0;
    double sum_price = 0.0;
    double first_price = 0.0;
    double first_std_err = 0.0;
    double min_time = 0.0;

    for (int run = 0; run < nruns; run++) {
        double start_time, finish_time;
        double std_err;

        GET_TIME(start_time);
        double price = mc_price(n, nthreads, gen, (long long)run * n, &std_err);
        GET_TIME(finish_time);
        double time_diff = finish_time - start_time;

        if (run == 0) {
            first_price = price;
            first_std_err = std_err;
            min_time = time_diff;
        }
	else if (time_diff < min_time) {
            min_time = time_diff;
        }

        double err = price - exact;
        sum_err2 += err * err;
        sum_price += price;
    }

    double rms_err = sqrt(sum_err2 / nruns);

    printf("Генератор: %s, N = %lld, потоков = %d, запусков = %d\n",
           gen == GEN_MCG59 ? "MCG59" : "Соболь", n, nthreads, nruns);
    printf("Формула Блэка-Шоулса:  %.8f\n", exact);
    printf("Монте-Карло (1-й запуск): %.8f\n", first_price);
    if (nruns > 1) {
        printf("Монте-Карло (среднее по запускам): %.8f\n", sum_price / nruns);
    }
    printf("Среднеквадратичная ошибка: %.3e\n", rms_err);
    if (gen == GEN_MCG59) {
        printf("Стандартная ошибка оценки (1-й запуск): %.3e\n", first_std_err);
    }
    printf("Время вычислений (минимум по запускам): %.6f секунд\n", min_time);

    FILE* fp = fopen("results_task4.csv", "a");
    if (!fp) {
        perror("Ошибка открытия файла .csv");
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    if (ftell(fp) == 0) {
        fprintf(fp, "generator,N,threads,runs,exact,mean_price,rms_error,time\n");
    }
    fprintf(fp, "%s,%lld,%d,%d,%.8f,%.8f,%.3e,%.6f\n",
            gen == GEN_MCG59 ? "mcg59" : "sobol", n, nthreads, nruns,
            exact, sum_price / nruns, rms_err, min_time);
    fclose(fp);

    return 0;
}
