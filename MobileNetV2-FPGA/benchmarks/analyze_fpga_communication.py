import csv
import json
from pathlib import Path
from statistics import mean, stdev

BASE = Path("results")
OUT = BASE / "analisis_heterogeneo"
OUT.mkdir(exist_ok=True)

summary = []

for mode in ("baseline", "optimized"):

    folder = BASE / mode

    with (folder / "python_profile.csv").open() as f:
        python_rows = [
            r for r in csv.DictReader(f)
            if r["phase"] == "measured"
        ]

    assert len(python_rows) == 120

    samples = []

    for r in python_rows:

        rep = int(r["repetition"])

        with (folder / f"sequential_profile_rep{rep}.csv").open() as f:
            nodes = list(csv.DictReader(f))

        assert nodes

        total = (
            float(r["total_profile_ms"])
            + float(r["unaccounted_ms"])
        )

        sample = {
            "repetition": rep,
            "node_count": len(nodes),
            "latency_ms": total
        }

        for key in (
            "preparation_ms", "upload_ms",
            "execution_ms", "download_ms",
            "conversion_ms", "cleanup_ms",
            "unaccounted_ms"
        ):
            sample["python_" + key] = float(r[key])

        for key in (
            "validation_ms", "preparation_ms",
            "closing_ms", "total_ms"
        ):
            sample["cpp_" + key] = float(nodes[0][key])

        for key in (
            "node_ms", "wrapper_ms",
            "node_preparation_ms", "completion_ms"
        ):
            sample["cpp_sum_" + key] = sum(
                float(n[key]) for n in nodes
            )

        sample["explicit_io_ms"] = (
            sample["python_upload_ms"]
            + sample["python_download_ms"]
        )

        sample["explicit_io_percent"] = (
            100 * sample["explicit_io_ms"] / total
        )

        sample["wrapper_percent"] = (
            100 * sample["cpp_sum_wrapper_ms"] / total
        )

        sample["outside_wrapper_ms"] = (
            total - sample["cpp_sum_wrapper_ms"]
        )

        samples.append(sample)

    with (OUT / f"{mode}_samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)

    result = {"mode": mode, "samples": len(samples)}

    for key in samples[0]:
        if key == "repetition":
            continue

        values = [s[key] for s in samples]

        result[key] = mean(values)
        result[key + "_std"] = stdev(values)

    result["throughput_img_s"] = 1000 / result["latency_ms"]

    summary.append(result)

with (OUT / "summary_communication.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

print(json.dumps(summary, indent=4))
