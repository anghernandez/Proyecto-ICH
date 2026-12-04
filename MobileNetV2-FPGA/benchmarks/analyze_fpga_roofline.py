import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

BASE = Path("results")
OUT = BASE / "analisis_heterogeneo"

with (OUT / "memory_summary.csv").open() as f:
    memory = list(csv.DictReader(f))

timings = {}

for mode in ("baseline", "optimized"):
    with (BASE / mode / "operation_summary.csv").open() as f:
        timings[mode] = {
            r["operation"]: float(r["mean_ms"])
            for r in csv.DictReader(f)
        }

names = {
    "Conv2D": "Conv2D",
    "Depthwise Conv2D": "Depthwise",
    "Pointwise Conv2D": "Pointwise"
}

rows = []

for r in memory:
    op = r["operation"]

    for mode in ("baseline", "optimized"):

        flops = int(r["flops"])
        traffic = int(r[mode + "_bytes"])
        latency = timings[mode][names[op]]

        rows.append({
            "operation": op,
            "mode": mode,
            "flops": flops,
            "logical_bytes": traffic,
            "intensity": flops / traffic,
            "latency_ms": latency,
            "gflops": flops / (latency * 1e6),
            "logical_bandwidth_GBs": traffic / (latency * 1e6)
        })

with (OUT / "roofline_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

x = np.logspace(-2, 2, 500)

configs = [
    ("Pointwise Conv2D", 6.4, 0.8, "pointwise"),
    ("Depthwise Conv2D", 0.4 / 9, 2.4, "depthwise")
]

for op, peak, bw, filename in configs:

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.loglog(
        x, np.minimum(peak, bw * x),
        "--", label="Limite teorico Roofline"
    )

    if filename == "pointwise":
        ax.loglog(
            x, 1 / (1 / peak + 1 / (bw * x)),
            ":", label="Modelo sin solapamiento"
        )

    for r in rows:

        if r["operation"] != op:
            continue

        ax.scatter(
            r["intensity"], r["gflops"],
            s=80,
            label=r["mode"].capitalize()
        )

    ax.set_xlabel("Intensidad aritmetica estimada [FLOP/byte]")
    ax.set_ylabel("Rendimiento efectivo [GFLOP/s]")
    ax.set_title(op + " - AMD Kria KV260")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()

    fig.savefig(OUT / f"roofline_{filename}.pdf")
    plt.close(fig)

for r in rows:
    print(
        r["operation"], r["mode"],
        "AI =", round(r["intensity"], 4),
        "GFLOPS =", round(r["gflops"], 5),
        "GB/s logicos =", round(r["logical_bandwidth_GBs"], 5)
    )
