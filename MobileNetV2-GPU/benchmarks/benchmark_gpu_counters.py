import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v2

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["pytorch", "tensorrt"],
                    required=True)
parser.add_argument("--engine")
parser.add_argument("--warmup", type=int, default=8)
parser.add_argument("--repeats", type=int, default=1)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

image = Image.open(
    ROOT / "test_images/imagen.jpeg"
).convert("RGB")

x = preprocess(image).unsqueeze(0).cuda().contiguous()

model = mobilenet_v2(pretrained=True).cuda().eval()

with torch.no_grad():
    expected = model(x)

torch.cuda.synchronize()

if args.mode == "pytorch":

    def infer():
        return model(x)

else:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    with open(args.engine, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())

    assert engine is not None

    context = engine.create_execution_context()

    output = torch.empty(
        (1, 1000), device="cuda", dtype=torch.float32
    )

    bindings = [0] * engine.num_bindings

    bindings[engine.get_binding_index("input")] = x.data_ptr()
    bindings[engine.get_binding_index("output")] = output.data_ptr()

    def infer():
        assert context.execute_v2(bindings)
        return output

with torch.no_grad():

    actual = infer()
    torch.cuda.synchronize()

    rmse = torch.sqrt(
        torch.mean((actual - expected) ** 2)
    ).item()

    assert rmse <= 1e-3
    assert actual.argmax().item() == expected.argmax().item()

    print("Modo:", args.mode, flush=True)
    print("RMSE:", rmse, flush=True)

    for _ in range(args.warmup):
        infer()

    torch.cuda.synchronize()

    # Ventana de perfilado
    torch.cuda.profiler.start()

    for _ in range(args.repeats):
        infer()

    torch.cuda.synchronize()
    torch.cuda.profiler.stop()

print("Inferencias perfiladas:", args.repeats, flush=True)
