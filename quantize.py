"""Quantise a trained half-image network for the ESP32-S3 with ESP-PPQ, and draw samples
through the quantised network (ESP-PPQ's simulation of the device's integer arithmetic)
to compare with the full-precision ones.

    .venv/bin/python quantize.py runs/h64w [w8a8|w8a16] [bias,equal,lsq]

The third argument turns on ESP-PPQ calibration passes: bias correction, layer
equalisation and LSQ (learnt step sizes).

Calibrates on the inputs the network really sees: the 20 sampling steps of 8 butterflies.
Writes runs/<variant>/model_<quant>.espdl and runs/<variant>/quant-<quant>.png (float on the
top four rows, quantised underneath, same seeds).
"""
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

import train
from unet import UNet

run = sys.argv[1].rstrip("/")
quant = sys.argv[2] if len(sys.argv) > 2 else "w8a8"
passes = sys.argv[3].split(",") if len(sys.argv) > 3 else []
tag = quant + "".join("-" + p for p in passes)
cfg = {"variant": os.path.basename(run), "pred": "eps"}
if os.path.exists(f"{run}/config.json"):
    cfg = json.load(open(f"{run}/config.json"))
name, PRED = cfg["variant"], cfg["pred"]
H, W, STEPS = 64, 32, 20
model = UNet(train.HALF[name], name in train.SEPARABLE)
model.load_state_dict(torch.load(f"{run}/model.pt", map_location="cpu"))
model.eval()
A = train.alphas_bar


@torch.no_grad()
def sample(net, n, seed, record=None):
    """The device's sampler, one butterfly at a time (batch 1, as on the board)."""
    out = []
    for k in range(n):
        g = torch.Generator().manual_seed(seed * 1000 + k)
        x = torch.randn(1, 3, H, W, generator=g)
        ts = torch.linspace(1, 0, STEPS + 1)
        for i in range(STEPS):
            t, tn = ts[i], ts[i + 1]
            a, an = A(t), A(tn)
            inp = train.with_t(x, torch.full((1,), float(t)))
            if record is not None:
                record.append(inp[0])
            y = net(inp)
            if PRED == "v":
                x0 = (a.sqrt() * x - (1 - a).sqrt() * y).clamp(-1, 1)
            else:
                x0 = ((x - (1 - a).sqrt() * y) / a.sqrt()).clamp(-1, 1)
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = an.sqrt() * x0 + (1 - an).sqrt() * eps
        out.append(x)
    return torch.cat(out)


calib = []
sample(model, 8, seed=99, record=calib)

from esp_ppq.api import espdl_quantize_torch  # noqa: E402
from esp_ppq.api.setting import QuantizationSettingFactory  # noqa: E402
from esp_ppq.executor import TorchExecutor  # noqa: E402

setting = QuantizationSettingFactory.espdl_setting()
setting.bias_correct = "bias" in passes
setting.equalization = "equal" in passes
setting.lsq_optimization = "lsq" in passes

graph = espdl_quantize_torch(
    model=model, espdl_export_file=f"{run}/model_{tag}.espdl", setting=setting,
    calib_dataloader=DataLoader(calib, batch_size=1), calib_steps=len(calib),
    input_shape=[1, 4, H, W], target="esp32s3", quant_type=quant, device="cpu",
    error_report=False, verbose=0)
ex = TorchExecutor(graph, device="cpu")


def qnet(x):
    return ex.forward(x)[0]


n = 32
fp = sample(model, n, seed=1)
q = sample(qnet, n, seed=1)
diff = (fp - q).abs().mean().item() * 127.5
print(f"{tag}: mean difference from full precision {diff:.1f} levels out of 255")
train.save_grid(train.mirror(torch.cat([fp[:16], q[:16]])), f"{run}/quant-{tag}.png")
bias = (fp - q).mean((0, 2, 3)) * 127.5
print(f"{run}/quant-{tag}.png, {run}/model_{tag}.espdl "
      f"({os.path.getsize(f'{run}/model_{tag}.espdl') // 1024} KB); colour shift R G B "
      f"{[round(v, 1) for v in bias.tolist()]}")
