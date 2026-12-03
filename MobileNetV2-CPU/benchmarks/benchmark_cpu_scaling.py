import argparse
import json
import time
import sys
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import (
    mobilenet_v2,
    MobileNet_V2_Weights,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cpp_kernels
from models import CppMobileNetV2

parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, required=True)
parser.add_argument("--warmup", type=int, default=8)
parser.add_argument("--repeats", type=int, default=120)
args = parser.parse_args()

# Mantener fija la configuración de PyTorch.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

weights = MobileNet_V2_Weights.IMAGENET1K_V1

reference = mobilenet_v2(weights=weights).eval()

model = CppMobileNetV2(num_classes=1000)
model.load_pytorch_weights(reference)
model.eval()

image = Image.open(
    ROOT / "test_images/imagen.jpeg"
).convert("RGB")

x = weights.transforms()(image).unsqueeze(0)

with torch.inference_mode():
    expected = reference(x)

    # Configurar OpenMP después de ejecutar la referencia.
    actual_threads = cpp_kernels.set_omp_threads(args.threads)

    if actual_threads != args.threads:
        raise RuntimeError("Cantidad incorrecta de hilos")

    output = model(x)

    error = expected - output
    rmse = torch.sqrt(torch.mean(error ** 2)).item()
    max_error = torch.max(torch.abs(error)).item()

    prediction_match = (
        expected.argmax(dim=1).item()
        == output.argmax(dim=1).item()
    )

    if rmse > 1e-3 or not prediction_match:
        raise RuntimeError("Validacion numerica fallida")

    print(f"Hilos efectivos: {actual_threads}")
    print(f"RMSE: {rmse:.8e}")

    # Calentamiento.
    for _ in range(args.warmup):
        model(x)

    # Medicion de inferencia completa.
    times = []

    for _ in range(args.repeats):
        start = time.perf_counter_ns()
        output = model(x)
        end = time.perf_counter_ns()

        times.append((end - start) / 1e6)

times = np.asarray(times)

result = {
    "threads_requested": args.threads,
    "threads_effective": actual_threads,
    "cpu_affinity": sorted(os.sched_getaffinity(0)),
    "batch_size": 1,
    "warmup": args.warmup,
    "repeats": args.repeats,
    "mean_ms": float(np.mean(times)),
    "median_ms": float(np.median(times)),
    "std_ms": float(np.std(times, ddof=1)),
    "p95_ms": float(np.percentile(times, 95)),
    "min_ms": float(np.min(times)),
    "max_ms": float(np.max(times)),
    "throughput_img_s": float(1000 / np.mean(times)),
    "rmse": rmse,
    "max_error": max_error,
    "prediction_match": prediction_match,
    "times_ms": times.tolist(),
}

directory = ROOT / "results/cpu_scaling"
directory.mkdir(parents=True, exist_ok=True)

path = directory / f"threads_{args.threads}.json"

with open(path, "w") as f:
    json.dump(result, f, indent=4)

np.save(
    directory / f"logits_{args.threads}.npy",
    output.detach().cpu().numpy()
)

print(json.dumps(
    {k: v for k, v in result.items() if k != "times_ms"},
    indent=4
))

print("Resultados guardados en:", path)
