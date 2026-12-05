"""A small diffusion UNet, sized for the ESP32-S3.

Only layers ESP-DL runs: Conv, Swish, Add, Concat and nearest Resize. The timestep goes
in as a fourth input channel (a constant plane), so the network has one input.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# The 8-bit training layers and the cache-aware 3x3 conv live in the esp32-ai library
# (src/espdl.py), so other ESP-DL networks can use them; see README.md for installing it.
from espdl import CACHE_WEIGHTS, ActQ, Conv, conv3, fake_quant  # noqa: F401


class Block(nn.Module):
    def __init__(self, cin, cout, sep=False):
        super().__init__()
        self.c1 = conv3(cin, cout, sep)
        self.c2 = conv3(cout, cout, sep)
        self.skip = Conv(cin, cout, 1) if cin != cout else nn.Identity()
        self.q1, self.q2, self.q3 = ActQ(), ActQ(), ActQ()   # after each Swish and the Add

    def forward(self, x):
        h = self.q1(F.silu(self.c1(x)))
        h = self.c2(h)
        return self.q3(F.silu(self.q2(h + self.skip(x))))


class UNet(nn.Module):
    def __init__(self, ch=(32, 64, 128), sep=False):
        super().__init__()
        self.inp = Conv(4, ch[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(Block(c, co, sep))
            c = co
            if i < len(ch) - 1:
                self.pool.append(Conv(c, c, 3, stride=2, padding=1))
        self.mid = Block(c, c, sep)
        self.up = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.up.append(Block(c + co, co, sep))
            c = co
        self.out = Conv(c, 3, 3, padding=1)
        self.qin = ActQ()
        self.qcat = nn.ModuleList(ActQ() for _ in self.up)

    def forward(self, x):
        h = self.inp(self.qin(x))
        skips = []
        for i, b in enumerate(self.down):
            h = b(h)
            if i < len(self.pool):
                skips.append(h)
                h = self.pool[i](h)
        h = self.mid(h)
        for b, q in zip(self.up, self.qcat):
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = b(q(torch.cat([h, skips.pop()], 1)))
        return self.out(h)


def macs(model, size):
    total = 0

    def hook(m, i, o):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]

    hs = [m.register_forward_hook(hook) for m in model.modules()]
    model(torch.randn(1, 4, size, size))
    for h in hs:
        h.remove()
    return total


VARIANTS = {   # name: (image size, channels per level)
    "s64": (64, (16, 32, 64)),
    "m64": (64, (32, 64, 128)),
    "m32": (32, (32, 64, 128)),
}

