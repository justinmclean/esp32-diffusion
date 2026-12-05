"""Train the small diffusion UNet (unet.py) on 64 x 64 images, then sample with the
same 20-step schedule the device would run.

    .venv/bin/python train.py data/butterflies.parquet --variant s64 --steps 20000

Half-image variants (h64, h64w) learn only the left half of a butterfly, 64 high and 32 wide,
from both halves of each training image (the right one mirrored); the sample sheets mirror
it back into a whole butterfly.

--pred v trains the network to predict v (a mix of image and noise) instead of the noise,
so its errors are not magnified in the early steps. --qat_steps N trains the last N steps
with weights rounded to 8 bits as ESP-DL stores them; add --qat_act to round the
activations (each layer's output) to 8 bits too.

Writes runs/<run>/model.pt, config.json and samples-<step>.png, where <run> is the variant
plus -v and -qat when those are on.
"""
import argparse
import io
import json
import math
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

from espdl import set_qat  # noqa: E402
from unet import UNet, VARIANTS  # noqa: E402

T = 1000   # training noise levels

# Half-image variants: name -> channels per level. h64 is s64's network on half the pixels
# (half the work); h64w is wider, for about the same work per step as s64.
HALF = {"h64": (16, 32, 64), "h64w": (24, 48, 96), "h64s": (24, 48, 96)}
SEPARABLE = {"h64s"}   # big 3x3 layers split to fit the ESP32-S3 cache (unet.conv3)


def alphas_bar(t):   # cosine schedule, t in [0, 1]; never exactly 0, so t = 1 can be undone
    return (torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2).clamp(min=1e-4)


def load_images(path, size):
    tab = pq.read_table(path)
    col = "image"
    out = []
    for cell in tab.column(col).to_pylist():
        img = Image.open(io.BytesIO(cell["bytes"])).convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))   # cut-outs go on white
        img = Image.alpha_composite(bg, img).convert("RGB")
        w, h = img.size   # pad to square, keep the whole butterfly
        s = max(w, h)
        sq = Image.new("RGB", (s, s), (255, 255, 255))
        sq.paste(img, ((s - w) // 2, (s - h) // 2))
        sq = sq.resize((size, size), Image.LANCZOS)
        out.append(np.asarray(sq))
    x = torch.tensor(np.stack(out)).permute(0, 3, 1, 2).float() / 127.5 - 1
    return x


def with_t(x, t):   # the timestep as a fourth channel, as the device feeds it
    return torch.cat([x, t.view(-1, 1, 1, 1).expand(-1, 1, *x.shape[2:])], 1)


@torch.no_grad()
def sample(model, n, size, steps, device, seed=0, width=None, pred="eps"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(n, 3, size, width or size, generator=g).to(device)
    ts = torch.linspace(1, 0, steps + 1)
    for i in range(steps):   # DDIM, deterministic
        t, tn = ts[i], ts[i + 1]
        a, an = alphas_bar(t), alphas_bar(tn)
        out = model(with_t(x, torch.full((n,), float(t), device=device)))
        if pred == "v":
            x0 = (a.sqrt() * x - (1 - a).sqrt() * out).clamp(-1, 1)
        else:
            x0 = ((x - (1 - a).sqrt() * out) / a.sqrt()).clamp(-1, 1)
        eps = (x - a.sqrt() * x0) / (1 - a).sqrt()   # match the clipped x0, or early steps blow up
        x = an.sqrt() * x0 + (1 - an).sqrt() * eps
    return x


def mirror(x):   # a left half and its reflection: the whole butterfly
    return torch.cat([x, x.flip(3)], 3)


def save_grid(x, path, cols=8):
    x = ((x.clamp(-1, 1) + 1) * 127.5).byte().cpu().permute(0, 2, 3, 1).numpy()
    n, h, w, _ = x.shape
    rows = (n + cols - 1) // cols
    grid = np.full((rows * (h + 2), cols * (w + 2), 3), 30, np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        grid[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = x[i]
    Image.fromarray(grid).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--variant", default="s64", choices=list(VARIANTS) + list(HALF))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--sample_steps", type=int, default=20)
    ap.add_argument("--pred", default="eps", choices=["eps", "v"])
    ap.add_argument("--qat_steps", type=int, default=0)
    ap.add_argument("--qat_act", action="store_true")
    args = ap.parse_args()

    half = args.variant in HALF
    size, ch = (64, HALF[args.variant]) if half else VARIANTS[args.variant]
    width = size // 2 if half else size
    show = mirror if half else (lambda x: x)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    name = args.variant + ("-v" if args.pred == "v" else "") + ("-qat" if args.qat_steps else "") + ("a" if args.qat_act else "")
    out = os.path.join("runs", name)
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/config.json", "w") as f:
        json.dump({"variant": args.variant, "pred": args.pred, "qat_steps": args.qat_steps, "qat_act": args.qat_act}, f)
    data = load_images(args.data, size)
    if half:   # left halves, and right halves mirrored so the body is on the right edge too
        data = torch.cat([data[..., :width], data.flip(3)[..., :width]])
    data = data.to(device)
    print(f"{len(data)} images at {size}x{width}, device {device}", flush=True)
    torch.manual_seed(0)
    sep = args.variant in SEPARABLE
    model = UNet(ch, sep).to(device)
    ema = UNet(ch, sep).to(device).eval()
    ema.load_state_dict(model.state_dict())
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if step == args.steps - args.qat_steps + 1 and args.qat_steps:
            # from here on every conv sees its weights rounded to 8 bits and, with
            # --qat_act, every layer's output too
            set_qat(weights=True, acts=args.qat_act)
            print(f"step {step}: 8-bit weights from here", flush=True)
        x0 = data[torch.randint(len(data), (args.batch,), device=device)]
        if not half:   # a flipped half would put the body on the wrong edge
            flip = torch.rand(args.batch, device=device) < 0.5
            x0 = torch.where(flip.view(-1, 1, 1, 1), x0.flip(3), x0)
        t = torch.rand(args.batch, device=device)
        a = alphas_bar(t).view(-1, 1, 1, 1)
        eps = torch.randn_like(x0)
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        target = a.sqrt() * eps - (1 - a).sqrt() * x0 if args.pred == "v" else eps
        loss = F.mse_loss(model(with_t(xt, t)), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
            for be, bm in zip(ema.buffers(), model.buffers()):   # activation ranges
                be.copy_(bm)
        if step % 500 == 0:
            print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if step % 5000 == 0 or step == args.steps:
            x = sample(ema, 32, size, args.sample_steps, device, width=width, pred=args.pred)
            save_grid(show(x), f"{out}/samples-{step}.png")
            torch.save(ema.state_dict(), f"{out}/model.pt")
    save_grid(show(data[:32]), f"{out}/training-images.png")


if __name__ == "__main__":
    main()
