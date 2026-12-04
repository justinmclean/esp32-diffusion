"""A small diffusion UNet, sized for the ESP32-S3.

Only layers ESP-DL runs: Conv, Swish, Add, Concat and nearest Resize. The timestep goes
in as a fourth input channel (a constant plane), so the network has one input.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant(w):
    """Round weights as ESP-DL stores them: int8, one power-of-two scale per tensor. The
    gradient passes straight through, so training can learn weights that round well."""
    scale = 2.0 ** torch.ceil(torch.log2(w.detach().abs().max().clamp(min=1e-8) / 127))
    q = (w / scale).round().clamp(-128, 127) * scale
    return w + (q - w).detach()


class ActQ(nn.Module):
    """Rounds activations to 8 bits as ESP-DL does (one power-of-two scale per tensor) when
    on = True. The range is a running average of the largest value seen in training; it is
    not saved, since ESP-PPQ sets the device's ranges itself when it quantises."""
    on = False

    def __init__(self):
        super().__init__()
        self.register_buffer("amax", torch.zeros(()), persistent=False)

    def forward(self, x):
        if not self.on:
            return x
        if self.training:
            m = x.detach().abs().max()
            self.amax.copy_(m if self.amax == 0 else 0.99 * self.amax + 0.01 * m)
        scale = 2.0 ** torch.ceil(torch.log2(self.amax.clamp(min=1e-8) / 127))
        q = (x / scale).round().clamp(-128, 127) * scale
        return x + (q - x).detach()


class Conv(nn.Conv2d):
    """A Conv2d that can train with its weights rounded to 8 bits (qat = True), and its
    output too (ActQ.on = True)."""
    qat = False

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.aq = ActQ()

    def forward(self, x):
        return self.aq(self._conv_forward(x, fake_quant(self.weight) if self.qat else self.weight, self.bias))


CACHE_WEIGHTS = 24 * 1024   # bytes of int8 weights a 3x3 layer may have and still run fast


def conv3(cin, cout, sep):
    """A 3x3 conv. With sep, one whose weights would not fit the ESP32-S3's 32 KB data cache
    is split depthwise then pointwise, as in MobileNet: a 3x3 per channel, then a 1x1 that
    mixes the channels."""
    if not sep or cin * cout * 9 <= CACHE_WEIGHTS:
        return Conv(cin, cout, 3, padding=1)
    return nn.Sequential(Conv(cin, cin, 3, padding=1, groups=cin), Conv(cin, cout, 1))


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

