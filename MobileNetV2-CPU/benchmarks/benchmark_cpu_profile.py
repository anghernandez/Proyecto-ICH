import argparse
import csv
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cpp_kernels
from models import CppMobileNetV2

parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, required=True)
parser.add_argument("--warmup", type=int, default=8)
parser.add_argument("--repeats", type=int, default=120)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

assert args.repeats > 1
assert cpp_kernels.profiling_compiled

args.output.mkdir(parents=True, exist_ok=False)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

cpp_kernels.set_profile_enabled(False)

weights = MobileNet_V2_Weights.IMAGENET1K_V1

reference = mobilenet_v2(weights=weights).eval()

model = CppMobileNetV2(num_classes=1000)
model.load_pytorch_weights(reference)
model.eval()

image = Image.open(
    ROOT / "test_images/imagen.jpeg"
).convert("RGB")

x = weights.transforms()(image).unsqueeze(0)

rows = []
totals = []
operation_samples = defaultdict(list)
signature = None

with torch.inference_mode():

    expected = reference(x)

    actual_threads = cpp_kernels.set_omp_threads(args.threads)

    assert actual_threads == args.threads

    output = model(x)

    difference = expected - output
    rmse = torch.sqrt(torch.mean(difference ** 2)).item()

    assert torch.isfinite(difference).all()
    assert rmse <= 1e-3
    assert expected.argmax().item() == output.argmax().item()

    cpp_kernels.set_profile_enabled(True)

    print(f"Hilos efectivos: {actual_threads}")
    print(f"RMSE: {rmse:.8e}")

    # Calentamiento.
    for _ in range(args.warmup):
        cpp_kernels.clear_profile_records()
        model(x)
        cpp_kernels.clear_profile_records()

    # Perfilado.
    for iteration in range(1, args.repeats + 1):

        cpp_kernels.clear_profile_records()

        start = time.perf_counter_ns()
        output = model(x)
        end = time.perf_counter_ns()

        total_ms = (end - start) / 1e6

        records = cpp_kernels.get_and_clear_profile_records()

        assert records, "No se generaron registros"

        current_signature = [
            (r["etapa"], r["forma_tensor"])
            for r in records
        ]

        if signature is None:
            signature = current_signature
        else:
            assert signature == current_signature

        accumulated = defaultdict(float)

        for index, record in enumerate(records):

            rows.append({
                "iteration": iteration,
                "call_index": index,
                **record
            })

            accumulated[record["etapa"]] += record["tiempo_ms"]

        kernel_ms = sum(accumulated.values())

        totals.append({
            "iteration": iteration,
            "inference_ms": total_ms,
            "kernels_ms": kernel_ms,
            "residual_ms": total_ms - kernel_ms
        })

        for operation, elapsed in accumulated.items():
            operation_samples[operation].append(elapsed)

        if iteration % 20 == 0:
            print(f"{iteration}/{args.repeats}", flush=True)

cpp_kernels.set_profile_enabled(False)

def save_csv(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

save_csv(args.output / "kernels.csv", rows)
save_csv(args.output / "inference.csv", totals)

mean_total = float(np.mean([
    r["inference_ms"] for r in totals
]))

summary = []

for operation, samples in operation_samples.items():

    assert len(samples) == args.repeats

    mean_ms = float(np.mean(samples))

    summary.append({
        "operation": operation,
        "samples": len(samples),
        "mean_ms": mean_ms,
        "median_ms": float(np.median(samples)),
        "std_ms": float(np.std(samples, ddof=1)),
        "p95_ms": float(np.percentile(samples, 95)),
        "fraction_percent": 100 * mean_ms / mean_total
    })

summary.sort(key=lambda r: r["mean_ms"], reverse=True)

save_csv(args.output / "summary.csv", summary)

metadata = {
    "threads_requested": args.threads,
    "threads_effective": actual_threads,
    "warmup": args.warmup,
    "repeats": args.repeats,
    "batch_size": 1,
    "precision": "FP32",
    "rmse": rmse,
    "calls_per_inference": len(signature),
    "mean_inference_ms": mean_total,
    "mean_kernels_ms": float(np.mean([
        r["kernels_ms"] for r in totals
    ])),
    "mean_residual_ms": float(np.mean([
        r["residual_ms"] for r in totals
    ]))
}

(args.output / "metadata.json").write_text(
    json.dumps(metadata, indent=4)
)

np.save(
    args.output / "logits.npy",
    output.detach().cpu().numpy()
)

print("\n===== RESUMEN =====")

for r in summary:
    print(
        f"{r['operation']:25s} "
        f"{r['mean_ms']:10.4f} ms "
        f"{r['fraction_percent']:8.2f}%"
    )

print(json.dumps(metadata, indent=4))
