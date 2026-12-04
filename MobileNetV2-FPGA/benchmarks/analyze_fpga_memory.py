import csv
import math
import re
from pathlib import Path
from collections import defaultdict

CPU = Path(
    "../MobileNetV2-CPU/results/cpu_roofline_kria/"
    "analysis/per_call.csv"
)

OUT = Path("results/analisis_heterogeneo")
OUT.mkdir(parents=True, exist_ok=True)

with CPU.open() as f:
    calls = [
        r for r in csv.DictReader(f)
        if int(r["threads"]) == 1
    ]

assert len(calls) == 151

rows = []

for r in calls:

    op = r["operation"]

    d = {
        k: int(v)
        for k, v in re.findall(r"(\w+)=([0-9]+)", r["shape"])
    }

    flops = int(r["flops"])
    useful = int(r["useful_bytes"])

    if op == "Pointwise Conv2D":

        B = d["batch_size"]
        Ci = d["input_channels"]
        Co = d["output_channels"]

        P = d["input_height"] * d["input_width"]

        mac = B * Ci * Co * P

        # Baseline: lecturas repetidas por MAC.
        baseline = 4 * (
            2 * mac + B * Co * P
        )

        # Optimizada: reutilizacion mediante tiling.
        groups = math.ceil(Co / 16)
        tiles = math.ceil(P / 64)

        input_reads = B * groups * Ci * P
        weight_reads = B * tiles * Co * Ci
        output_writes = B * Co * P

        optimized = 4 * (
            input_reads
            + weight_reads
            + output_writes
        )

    elif op == "Depthwise Conv2D":

        B = d["batch_size"]
        C = d["channels"]
        Ho = d["output_height"]
        Wo = d["output_width"]

        # FLOP de referencia: multiplicacion + suma.
        mac = flops // 2

        baseline = 4 * (
            2 * mac + B * C * Ho * Wo
        )

        optimized = baseline

    elif op == "Conv2D":

        B = d["batch_size"]
        Co = d["output_channels"]
        Ho = d["output_height"]
        Wo = d["output_width"]

        mac = flops // 2

        baseline = 4 * (
            2 * mac + B * Co * Ho * Wo
        )

        optimized = baseline

    else:
        continue

    rows.append({
        "call_index": r["call_index"],
        "operation": op,
        "flops": flops,
        "useful_bytes": useful,
        "baseline_bytes": baseline,
        "optimized_bytes": optimized,
        "baseline_intensity": flops / baseline,
        "optimized_intensity": flops / optimized,
        "traffic_reduction": baseline / optimized
    })

with (OUT / "memory_per_call.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

groups = defaultdict(list)

for row in rows:
    groups[row["operation"]].append(row)

summary = []

for op, group in groups.items():

    F = sum(r["flops"] for r in group)
    B = sum(r["baseline_bytes"] for r in group)
    O = sum(r["optimized_bytes"] for r in group)

    summary.append({
        "operation": op,
        "calls": len(group),
        "flops": F,
        "baseline_bytes": B,
        "optimized_bytes": O,
        "baseline_intensity": F / B,
        "optimized_intensity": F / O,
        "traffic_reduction": B / O,
        "traffic_reduction_percent": 100 * (1 - O / B)
    })

with (OUT / "memory_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

for r in summary:
    print()
    for k, v in r.items():
        print(f"{k}: {v}")
