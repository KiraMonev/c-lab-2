import csv
import re
import subprocess
import matplotlib.pyplot as plt

TRIAL_COUNTS = [1_000_000, 10_000_000, 100_000_000]
THREAD_COUNTS = [1, 2, 4, 6, 8, 12]
RUN_COUNT = 5

subprocess.run("wsl gcc -fopenmp task1.c -o task1", shell=True, check=True)

rows = []
series = {}

for n in TRIAL_COUNTS:
    print(f"\n=== Попыток: {n:_} ===")
    times_min, speedups, efficiencies = [], [], []
    base_time = None

    for p in THREAD_COUNTS:
        times = []
        for _ in range(RUN_COUNT):
            out = subprocess.check_output(
                f"wsl ./task1 {p} {n}",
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
        rows.append([n, p, f"{avg_t:.6f}", f"{min_t:.6f}", f"{s:.3f}", f"{e:.3f}"])
        print(f"Потоков {p:2d}: мин {min_t:.4f} с, среднее {avg_t:.4f} с, ускорение {s:.2f}x, эфф. {e:.2f}")

    series[n] = (times_min, speedups, efficiencies)

with open("results_task1.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["trials", "threads", "avg_time", "min_time", "speedup", "efficiency"])
    writer.writerows(rows)

plots = [
    ("task1_time.png", 0, "Время, сек", None),
    ("task1_speedup.png", 1, "Ускорение", "diag"),
    ("task1_efficiency.png", 2, "Эффективность", "one"),
]

for filename, idx, ylabel, ideal in plots:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in TRIAL_COUNTS:
        label = f"N = {n:_}".replace("_", " ")
        ax.plot(THREAD_COUNTS, series[n][idx], marker="o", linewidth=2, label=label)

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

print("\nСохранены results_task1.csv, task1_time.png, task1_speedup.png, task1_efficiency.png")
