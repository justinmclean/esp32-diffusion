"""Draw samples from a trained run: .venv/bin/python sample.py runs/s64 [steps] [seed]"""
import json
import os
import sys

import torch

import train
from unet import UNet, VARIANTS

run = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
name = os.path.basename(run.rstrip("/"))
cfg = {"variant": name, "pred": "eps"}
if os.path.exists(f"{run}/config.json"):
    cfg = json.load(open(f"{run}/config.json"))
name = cfg["variant"]
half = name in train.HALF
size, ch = (64, train.HALF[name]) if half else VARIANTS[name]
m = UNet(ch, name in train.SEPARABLE)
m.load_state_dict(torch.load(f"{run}/model.pt", map_location="cpu"))
m.eval()
x = train.sample(m, 32, size, steps, "cpu", seed, width=size // 2 if half else None, pred=cfg["pred"])
out = f"{run}/check-{steps}steps.png"
train.save_grid(train.mirror(x) if half else x, out)
print(out)
