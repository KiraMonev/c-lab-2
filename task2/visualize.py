import random
import subprocess
import matplotlib.pyplot as plt

N_POINTS = 60
THREADS = 4
INPUT_FILE = "sample_points.txt"
OUTPUT_FILE = "sample_result.txt"
IMAGE_FILE = "task2_result.png"

random.seed(42)
points = [(random.uniform(0.0, 100.0), random.uniform(0.0, 100.0)) for _ in range(N_POINTS)]

with open(INPUT_FILE, "w", encoding="utf-8") as f:
    f.write(f"{N_POINTS}\n")
    for x, y in points:
        f.write(f"{x:.6f} {y:.6f}\n")

subprocess.run("wsl gcc -fopenmp task2.c -o task2", shell=True, check=True)
subprocess.run(f"wsl ./task2 {THREADS} {INPUT_FILE} {OUTPUT_FILE}", shell=True, check=True)

with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

poly_count = int(lines[0])
poly = [tuple(map(float, line.split())) for line in lines[1 : 1 + poly_count]]

px = [p[0] for p in points]
py = [p[1] for p in points]
hx = [p[0] for p in poly] + [poly[0][0]]
hy = [p[1] for p in poly] + [poly[0][1]]

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(px, py, s=28, color="#3b82f6", label=f"Исходные точки ({N_POINTS})")
ax.plot(hx, hy, "-", color="#dc2626", linewidth=2, label=f"Выпуклая оболочка ({poly_count} вершин)")
ax.scatter(hx[:-1], hy[:-1], s=55, color="#dc2626", zorder=5)

for idx, (x, y) in enumerate(poly, start=1):
    ax.annotate(
        str(idx),
        (x, y),
        textcoords="offset points",
        xytext=(5, 5),
        fontsize=9,
        color="#991b1b",
    )

ax.set_xlabel("x", fontsize=11)
ax.set_ylabel("y", fontsize=11)
ax.set_title("Выпуклая оболочка (обход против часовой стрелки)", fontsize=12)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10)
ax.set_aspect("equal", adjustable="datalim")
plt.tight_layout()
plt.savefig(IMAGE_FILE, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Сохранена визуализация {IMAGE_FILE}")
