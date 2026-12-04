import csv
import json
import re
import sys

from pathlib import Path
from statistics import mean, stdev

BASE = Path("resultados/analisis_heterogeneo")
OUT = BASE / "roofline/analysis"
OUT.mkdir(parents=True, exist_ok=True)

def read_metrics(path):
    lines = path.read_text().splitlines()
    start = next(
        i for i, line in enumerate(lines)
        if line.startswith('"Device","Kernel"')
    )
    return list(csv.DictReader(lines[start:]))

def select(rows, metric):
    selected = [
        r for r in rows
        if r.get("Metric Name") == metric
    ]
    assert selected, metric
    return selected

def numeric(value):
    return float(value.replace(",", "").replace("%", ""))

def total(rows):
    return sum(
        int(r["Invocations"]) * numeric(r["Avg"])
        for r in rows
    )

def calls(rows):
    return sum(int(r["Invocations"]) for r in rows)

def weighted_mean(rows):
    return total(rows) / calls(rows)

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

# Techos experimentales
roofs = {"FMA": [], "Triad": []}

for path in sorted(
    (BASE / "roofline/definitive").glob("round_*.csv")
):
    with path.open() as f:
        for row in csv.DictReader(f):
            roofs[row["test"]].append(float(row["value"]))

assert len(roofs["FMA"]) == 30
assert len(roofs["Triad"]) == 30

peak = mean(roofs["FMA"])
bandwidth = mean(roofs["Triad"])
ridge = peak / bandwidth

# Contadores de hardware
samples = []

for mode in ("pytorch", "tensorrt"):
    for r in range(1, 4):

        folder = (
            BASE / "counters/definitive"
            / "round_{}".format(r) / mode
        )

        arithmetic = read_metrics(folder / "arithmetic.csv")
        memory = read_metrics(folder / "memory.csv")

        fp32 = select(arithmetic, "flop_count_sp")
        special = select(arithmetic, "flop_count_sp_special")
        occ = select(memory, "achieved_occupancy")
        sm = select(memory, "sm_efficiency")
        dram = select(memory, "dram_utilization")
        reads = select(memory, "l2_read_transactions")
        writes = select(memory, "l2_write_transactions")

        # Grupos cuyo mínimo de utilización DRAM fue 10.
        dram_max_calls = sum(
            int(row["Invocations"])
            for row in dram
            if re.search(r"\(10\)", row["Min"])
        )

        samples.append({
            "mode": mode,
            "round": r,
            "kernel_calls": calls(fp32),
            "fp32_flops": total(fp32),
            "special_operations": total(special),
            "occupancy_invocation_mean_percent":
                100 * weighted_mean(occ),
            "sm_activity_invocation_mean_percent":
                weighted_mean(sm),
            "dram_max_group_calls_percent":
                100 * dram_max_calls / calls(dram),
            "l2_read_transactions": total(reads),
            "l2_write_transactions": total(writes)
        })

write_csv(OUT / "samples_counters.csv", samples)

# Latencias sin instrumentación y sin transferencias
latencies = {"pytorch": 26.3283}

with (BASE / "comunicacion/summary_communication.csv").open() as f:
    for row in csv.DictReader(f):
        if row["mode"] == "without_transfers":
            latencies["tensorrt"] = float(row["latency_ms"])

# Carga analítica común de referencia, obtenida
# previamente con la implementación CPU.
reference_flops = 626596936
reference_bytes = 173065024
reference_ai = reference_flops / reference_bytes

summary = []

for mode in ("pytorch", "tensorrt"):

    group = [r for r in samples if r["mode"] == mode]

    row = {"mode": mode}

    for key in group[0]:
        if key in ("mode", "round"):
            continue

        values = [r[key] for r in group]
        row[key] = mean(values)
        row[key + "_std"] = stdev(values)

    latency = latencies[mode]

    row.update({
        "latency_ms": latency,
        "measured_gflops":
            row["fp32_flops"] / (latency * 1e6),
        "reference_ai": reference_ai,
        "reference_gflops":
            reference_flops / (latency * 1e6)
    })

    row["fp32_peak_percent"] = (
        100 * row["measured_gflops"] / peak
    )

    summary.append(row)

write_csv(OUT / "summary_counters.csv", summary)

roof_summary = {
    "peak_gflops": peak,
    "peak_std": stdev(roofs["FMA"]),
    "bandwidth_gbs": bandwidth,
    "bandwidth_std": stdev(roofs["Triad"]),
    "ridge_flop_byte": ridge,
    "reference_flops": reference_flops,
    "reference_bytes": reference_bytes,
    "reference_ai": reference_ai
}

(OUT / "roofs.json").write_text(
    json.dumps(roof_summary, indent=4)
)

print(json.dumps(roof_summary, indent=4))
print(json.dumps(summary, indent=4))

# Gráfica opcional: puede generarse desde la ProBook.
if "--plot" in sys.argv:

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [10 ** (-2 + i * 5 / 499) for i in range(500)]
    y = [min(peak, bandwidth * v) for v in x]

    plt.figure(figsize=(8, 5))
    plt.loglog(x, y, label="Techo experimental")
    plt.axvline(ridge, linestyle="--",
                label="Punto de transición")

    for row in summary:
        plt.scatter(
            row["reference_ai"],
            row["reference_gflops"],
            s=65,
            label=row["mode"]
        )

    plt.xlabel("Intensidad aritmética analítica (FLOP/byte)")
    plt.ylabel("Rendimiento de referencia (GFLOP/s)")
    plt.title("Roofline orientativo: NVIDIA Jetson Nano")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(OUT / "roofline_global.pdf"))
    plt.close()
