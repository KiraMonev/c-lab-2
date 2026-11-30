/*
 * Сборка: gcc -fopenmp task2.c -o task2
 * Запуск: ./task2 <потоки> <входной_файл> [выходной_файл]
 * Пример: ./task2 4 points.txt output.txt
 */

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "timer.h"

struct Point {
    double x;
    double y;
};

struct Poly {
    int left;
    int right;
};

int thread_count;
int point_count;
int min_size;
struct Point* points;
struct Point* buf;
int* next_p; // против часовой
int* prev_p; // по часовой

int compare_points(const void* pa, const void* pb) {
    struct Point* a = (struct Point*) pa;
    struct Point* b = (struct Point*) pb;
    if (a->x < b->x) return -1;
    if (a->x > b->x) return 1;
    if (a->y < b->y) return -1;
    if (a->y > b->y) return 1;
    return 0;
}

// больше 0 если точка b выше прямой через o и a
double side(struct Point o, struct Point a, struct Point b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

void sort_points(int start_i, int end_i) {
    if (end_i - start_i <= min_size) {
        qsort(&points[start_i], end_i - start_i, sizeof(struct Point), compare_points);
        return;
    }

    int mid = start_i + (end_i - start_i) / 2;

    // левая часть
    #pragma omp task shared(points, buf, min_size) firstprivate(start_i, mid)
    sort_points(start_i, mid);

    // правая часть
    sort_points(mid, end_i);

    #pragma omp taskwait

    // слияние двух плоскостей
    int l = start_i;
    int r = mid;
    int out = start_i;

    while (l < mid && r < end_i) {
        if (compare_points(&points[l], &points[r]) < 0) {
            buf[out] = points[l];
            l++;
        } else {
            buf[out] = points[r];
            r++;
        }
        out++;
    }
    while (l < mid) {
        buf[out] = points[l];
        l++;
        out++;
    }
    while (r < end_i) {
        buf[out] = points[r];
        r++;
        out++;
    }

    for (int i = start_i; i < end_i; i++) {
        points[i] = buf[i];
    }
}

struct Poly merge_poly(struct Poly left_p, struct Poly right_p) {
    // верхняя касательная от ближних краев
    int l = left_p.right;
    int r = right_p.left;
    int changed = 1;
    double s;

    while (changed) {
        changed = 0;
        // правая оболочка вверх
        while ((s = side(points[l], points[r], points[prev_p[r]])) > 0 || (s == 0 && prev_p[r] > r)) {
            r = prev_p[r];
            changed = 1;
        }
        // левая оболочка вверх
        while ((s = side(points[l], points[r], points[next_p[l]])) > 0 || (s == 0 && next_p[l] < l)) {
            l = next_p[l];
            changed = 1;
        }
    }
    int l_top = l;
    int r_top = r;

    // нижняя касательная
    l = left_p.right;
    r = right_p.left;
    changed = 1;

    while (changed) {
        changed = 0;
        // правая оболочка вниз
        while ((s = side(points[l], points[r], points[next_p[r]])) < 0 || (s == 0 && next_p[r] > r)) {
            r = next_p[r];
            changed = 1;
        }
        // левая оболочка вниз
        while ((s = side(points[l], points[r], points[prev_p[l]])) < 0 || (s == 0 && prev_p[l] < l)) {
            l = prev_p[l];
            changed = 1;
        }
    }
    int l_bot = l;
    int r_bot = r;

    // склеиваем кольца против часовой
    next_p[r_top] = l_top;
    prev_p[l_top] = r_top;

    next_p[l_bot] = r_bot;
    prev_p[r_bot] = l_bot;

    struct Poly res;
    res.left = left_p.left;
    res.right = right_p.right;
    return res;
}

struct Poly build_poly(int start_i, int end_i) {
    struct Poly res;
    int count = end_i - start_i;

    // база для 1 и 2 точек
    if (count == 1) {
        next_p[start_i] = start_i;
        prev_p[start_i] = start_i;
        res.left = start_i;
        res.right = start_i;
        return res;
    }

    if (count == 2) {
        int a = start_i;
        int b = start_i + 1;
        next_p[a] = b;
        prev_p[a] = b;
        next_p[b] = a;
        prev_p[b] = a;
        res.left = a;
        res.right = b;
        return res;
    }

    int mid = start_i + count / 2;
    struct Poly left_p;
    struct Poly right_p;

    if (count >= min_size) {
        #pragma omp task shared(left_p, points, next_p, prev_p, min_size) firstprivate(start_i, mid)
        left_p = build_poly(start_i, mid);

        right_p = build_poly(mid, end_i);

        #pragma omp taskwait
    } else {
        left_p = build_poly(start_i, mid);
        right_p = build_poly(mid, end_i);
    }

    return merge_poly(left_p, right_p);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Использование: %s <потоки> <входной_файл> [выходной_файл|none]\n", argv[0]);
        return 1;
    }

    thread_count = strtol(argv[1], NULL, 10);
    if (thread_count <= 0) {
        printf("Потоков должно быть > 0\n");
        return 1;
    }

    FILE* f = fopen(argv[2], "r");
    if (!f) {
        perror("Ошибка открытия файла");
        return 1;
    }

    fscanf(f, "%d", &point_count);

    points = malloc((size_t) point_count * sizeof(struct Point));
    buf = malloc((size_t) point_count * sizeof(struct Point));
    next_p = malloc((size_t) point_count * sizeof(int));
    prev_p = malloc((size_t) point_count * sizeof(int));

    if (!points || !buf || !next_p || !prev_p) {
        printf("Недостаточно памяти\n");
        fclose(f);
        return 1;
    }

    for (int i = 0; i < point_count; i++) {
        fscanf(f, "%lf %lf", &points[i].x, &points[i].y);
    }
    fclose(f);

    // мин размер куска для задач OpenMP
    min_size = point_count + 1;
    if (thread_count > 1) {
        min_size = point_count / (thread_count * 8); // примерно по 8 задач на поток
        if (min_size < 4096) {
            min_size = 4096;
        }
    }

    struct Poly res;
    res.left = 0;
    res.right = 0;

    double start, finish;
    GET_TIME(start);

    #pragma omp parallel num_threads(thread_count) default(none) \
            shared(points, buf, res, point_count)
    {
        #pragma omp single
        {
            sort_points(0, point_count);
            free(buf);
            buf = NULL;
            res = build_poly(0, point_count);
        }
    }

    GET_TIME(finish);

    // считаем количество вершин по кругу
    int res_count = 1;
    int cur = next_p[res.left];
    while (cur != res.left) {
        res_count++;
        cur = next_p[cur];
    }

    char* out_filename = "output.txt";
    if (argc >= 4) {
        out_filename = argv[3];
    }

    FILE* f_out = fopen(out_filename, "w");
    fprintf(f_out, "%d\n", res_count);
    cur = res.left;
    for (int i = 0; i < res_count; i++) {
        fprintf(f_out, "%.10g %.10g\n", points[cur].x, points[cur].y);
        cur = next_p[cur];
    }
    fclose(f_out);

    printf("Вершин в оболочке: %d\n", res_count);
    printf("Время: %f сек\n", finish - start);

    free(points);
    free(next_p);
    free(prev_p);

    return 0;
}
