import argparse
import json
import os
import select
import sys
import time
from pathlib import Path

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
parser.add_argument("--control", required=True)
parser.add_argument("--ack", required=True)
args = parser.parse_args()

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

control = os.open(args.control, os.O_RDWR)
ack = os.open(args.ack, os.O_RDWR)

def perf_command(command):
    os.write(control, (command + "\n").encode())

    if not select.select([ack], [], [], 10)[0]:
        raise RuntimeError("Sin respuesta de perf")

    response = os.read(ack, 128).decode().strip("\x00\r\n ")

    if response != "ack":
        raise RuntimeError(f"Respuesta inesperada: {response!r}")

with torch.inference_mode():

    expected = reference(x)

    threads = cpp_kernels.set_omp_threads(args.threads)
    assert threads == args.threads

    actual = model(x)

    rmse = torch.sqrt(
        torch.mean((expected - actual) ** 2)
    ).item()

    assert rmse <= 1e-3
    assert expected.argmax().item() == actual.argmax().item()

    for _ in range(args.warmup):
        model(x)

    # Ventana de medicion.
    perf_command("enable")

    start = time.perf_counter_ns()

    for _ in range(args.repeats):
        actual = model(x)

    end = time.perf_counter_ns()

    perf_command("disable")

elapsed = (end - start) / 1e9

os.close(control)
os.close(ack)

print(json.dumps({
    "threads": threads,
    "repeats": args.repeats,
    "rmse": rmse,
    "elapsed_seconds": elapsed,
    "mean_ms": elapsed * 1000 / args.repeats,
    "throughput_img_s": args.repeats / elapsed
}, indent=4))
