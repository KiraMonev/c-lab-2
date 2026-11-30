import csv
import math
import os
import random
import re
import subprocess
import matplotlib.pyplot as plt

CASES = [
    ("square", 100_000, "Квадрат, N = 100 000"),
    ("square", 1_000_000, "Квадрат, N = 1 000 000"),
    ("square", 10_000_000, "Квадрат, N = 10 000 000"),
    ("circle", 10_000_000, "Окружность, N = 10 000 000"),
]
THREAD_COUNTS = [1, 2, 4, 6, 8, 12]
RUN_COUNT = 5
TMP_INPUT = "_bench_input.txt"
WSL_INPUT = "/tmp/_bench_input.txt"

subprocess.run("wsl gcc -fopenmp task2.c -o task2", shell=True, check=True)


def make_input(shape, n, filename):
    rng = random.Random(42)
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"{n}\n")
        if shape == "square":
            for _ in range(n):
                x = rng.uniform(0.0, 1000.0)
                y = rng.uniform(0.0, 1000.0)
                f.write(f"{x:.4f} {y:.4f}\n")
        else:
            for _ in range(n):
                a = rng.uniform(0.0, 2.0 * math.pi)
                x = 1000.0 * math.cos(a)
                y = 1000.0 * math.sin(a)
                f.write(f"{x:.4f} {y:.4f}\n")


rows = []
series = {}

try:
    for shape, n, label in CASES:
        print(f"\n=== {label} ===", flush=True)
        make_input(shape, n, TMP_INPUT)
        subprocess.run(f"wsl cp {TMP_INPUT} {WSL_INPUT}", shell=True, check=True)

        times_min, speedups, efficiencies = [], [], []
        base_time = None

        for p in THREAD_COUNTS:
            times = []
            for _ in range(RUN_COUNT):
                out = subprocess.check_output(
                    f"wsl ./task2 {p} {WSL_INPUT} /dev/null",
                    shell=True,
                    text=True,
                    encoding="utf-8",
                )
                times.append(float(re.search(r"Время:\s+([0-9.]+)", out).group(1)))

            avg_t = sum(times) / len(times)
            min_t = min(times)
            if p == 1:
                base_time = min_t

            s = base_time / min_t
            e = s / p
            times_min.append(min_t)
            speedups.append(s)
            efficiencies.append(e)
            rows.append([shape, n, p, f"{avg_t:.6f}", f"{min_t:.6f}", f"{s:.3f}", f"{e:.3f}"])
            print(
                f"Потоков {p:2d}, мин {min_t:.4f} с, среднее {avg_t:.4f} с, ускорение {s:.2f}x, эфф. {e:.2f}",
                flush=True,
            )

        series[(shape, n)] = (times_min, speedups, efficiencies)
finally:
    for fname in (TMP_INPUT, "output.txt"):
        if os.path.exists(fname):
            os.remove(fname)
    subprocess.run(f"wsl rm -f {WSL_INPUT}", shell=True)

with open("results_task2.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["shape", "points", "threads", "avg_time", "min_time", "speedup", "efficiency"])
    writer.writerows(rows)

plots = [
    ("task2_time.png", 0, "Время, сек", None),
    ("task2_speedup.png", 1, "Ускорение", "diag"),
    ("task2_efficiency.png", 2, "Эффективность", "one"),
]

for filename, idx, ylabel, ideal in plots:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for shape, n, label in CASES:
        style = "--" if shape == "circle" else "-"
        marker = "s" if shape == "circle" else "o"
        ax.plot(THREAD_COUNTS, series[(shape, n)][idx], linestyle=style, marker=marker, linewidth=2, label=label)

    if ideal == "diag":
        ax.plot(THREAD_COUNTS, THREAD_COUNTS, "--", color="gray", label="Идеал")
    elif ideal == "one":
        ax.axhline(1.0, linestyle="--", color="gray", label="Идеал")

    ax.set_xlabel("Потоки", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(THREAD_COUNTS)
    ax.tick_params(labelsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

print("\nСохранены results_task2.csv, task2_time.png, task2_speedup.png, task2_efficiency.png")
