# ESP32 Diffusion

A diffusion model small enough for the ESP32-S3. It draws butterflies from pure noise in
10 steps, with the same kind of method as Stable Diffusion, but in 0.17 M parameters and
8-bit integers.

![Butterflies from the trained network](docs/samples.png)

It runs on an M5Stack CoreS3: the app in `app/` draws a butterfly in about 3 seconds,
showing the network's current guess after each step. Tap the screen for another.

| Forming, step by step | The app on the CoreS3 |
|---|---|
| ![Butterflies forming from noise](docs/forming.gif) | ![The app on the CoreS3](docs/app.png) |

## The trick: half a butterfly

Butterflies are symmetrical, so the network only draws the left half (64 high, 32 wide)
and the right half is its mirror image. Half the pixels means the network can be twice as
wide for the same work, and it never has to learn to make the two wings match.

The first attempt drew whole 64 x 64 images and got muddy shapes:

![Whole-image network](docs/full-image.png)

The half-image network gives the butterflies at the top, with a third less work per step.

It is not copying its training images. The median distance from a generated butterfly to
its nearest training image is 0.31, the same as from a real butterfly to its nearest other
one. The closest matches are pale butterflies, close mostly because both are largely white
background, and their wing patterns differ.

## Keeping the colours in 8 bits

The network is trained on the Mac with 32-bit numbers, but the board runs it with 8-bit
ones, which are faster and smaller but less exact. When the first network was cut down to
8 bits, its butterflies turned blue: small errors added up over the drawing steps. Two
changes fixed it:

- **Guessing the picture, not just the noise:** at each step the network makes a guess,
  and the sampler works out the finished butterfly from it. The first network guessed the
  noise. Early on, when the picture is almost all noise, getting the butterfly from that
  guess means dividing by a tiny number, so a small error in the guess became a big one
  in the picture. The new network guesses a mix of the butterfly and the noise (called
  v-prediction), which needs no such division, so small errors stay small.
- **Training with the rounding on:** the board can't hold a number like 0.0371 exactly, so
  it rounds it to the nearest value it can, such as 0.0391. Across every weight and every
  layer, those small errors add up. For the last quarter of training, the Mac does the
  same rounding, so the network learns to draw good butterflies in spite of it. This is
  called quantisation-aware training.

Full precision on the top two rows, 8-bit underneath, same starting noise:

![Full precision and 8-bit](docs/8bit.png)

| | Mean difference (out of 255) | Colour shift R, G, B |
|---|---|---|
| First network, 8-bit | about 45 | strong blue |
| First network, 8-bit with bias correction | 39.7 | +15, +6, -11 |
| v-prediction, weights rounded in training | 11.5 | +8, +10, +10 |
| v-prediction, weights and layer outputs rounded in training | 7.1 | +3, +3, +2 |
| The same, with split layers (the network in the app) | 6.8 | -2, -1, +2 |

## The network

A small UNet (`unet.py`) using only layers ESP-DL runs: convolutions, Swish, add,
concat and nearest-neighbour upsampling. The timestep goes in as a fourth input channel,
so the network has a single input.

| | |
|---|---|
| Image | 64 x 32 (left half), mirrored to 64 x 64 |
| Channels | 24, 48, 96 |
| Parameters | 0.17 M |
| Work per step | 116 M multiply-adds |
| 8-bit model | 210 KB |
| Sampler | DDIM, 10 steps, cosine schedule |

The trained model is in this repo, in `runs/h64s-v-qata/`. The same model, with a model
card, is on Hugging Face: [jmclean/esp32-diffusion](https://huggingface.co/jmclean/esp32-diffusion).

## Fitting the cache

The first version of this network, with plain 3x3 layers throughout (0.48 M parameters),
took 30 seconds a butterfly. ESP-DL's per-layer profile showed five layers taking 85% of
the time, running at about 30 M multiply-adds a second against 300 to 1,000 M for the rest.
Each of the five had more than 32 KB of weights, and the ESP32-S3's data cache in front of
PSRAM, where the weights live, is 32 KB.

Those five layers are now split into two, depthwise then pointwise, as in Google's
MobileNet: a 3x3 that looks at each channel by itself, then a 1x1 that mixes the channels
at each pixel (`conv3`, now in the esp32-ai library's `src/espdl.py`). For the 96-channel layers that is 10 KB of weights
instead of 83 KB, and a ninth of the arithmetic. Every layer's weights now fit the cache.
The network's time per butterfly dropped from 28.1 to 4.6 seconds, and the butterflies
are as good:

| Network, 20 steps | Parameters | Time per butterfly (model) | Whole butterfly |
|---|---|---|---|
| Plain 3x3 layers | 0.48 M | 28.1 s | 30.6 s |
| Split layers | 0.17 M | 4.6 s | 6.4 s |

The rest of the time is drawing the screen after every step.

## Fewer steps

The network was trained and first run with 20 steps, but 10 give butterflies you can't
tell apart, in half the time. In the 8-bit simulation, from the same starting noise:

| Steps | Difference from 20 steps (out of 255) | On the board |
|---|---|---|
| 20 | 0 | 6.4 s |
| 10 | 5.0 | 3.2 s |
| 7 | 8.0 | |
| 5 | 11.4, slightly softer | |

The difference at 10 steps is smaller than rounding to 8 bits costs on its own (6.8). The
app uses 10.

Distillation (training a second network to take one step where the first takes two) was
tried for 10 steps and came out grainier in 8 bits than simply taking 10 steps with this
network, so it isn't used.

## Files

| | |
|---|---|
| `train.py` | Trains a network and saves sample sheets every 5,000 steps |
| `sample.py` | Draws 32 samples from a trained run |
| `quantize.py` | Quantises a run with ESP-PPQ and compares 8-bit samples with full precision |
| `app/` | The CoreS3 app (PlatformIO), with the 8-bit network in `app/model/` |
| `unet.py` | The network |
| `runs/h64s-v-qata/` | The trained network: `model.pt` and the 8-bit `model_w8a8.espdl` |

## Running it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The 8-bit training layers, the
cache-aware 3x3 conv and the ESP-PPQ export come from the
[esp32-ai](https://github.com/justinmclean/esp32-ai) library (`src/espdl.py`), installed
without its own dependencies so the versions below stay as they are:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps "esp32-ai @ git+https://github.com/justinmclean/esp32-ai@3a4f9ff"
```

The training data is 1,000 public domain (CC0) butterfly photos from the Smithsonian, via
[huggan/smithsonian_butterflies_subset](https://huggingface.co/datasets/huggan/smithsonian_butterflies_subset)
(237 MB):

```bash
mkdir -p data && curl -L -o data/butterflies.parquet https://huggingface.co/datasets/huggan/smithsonian_butterflies_subset/resolve/main/data/train-00000-of-00001.parquet
```

Train (about 35 minutes on an Apple silicon Mac), then quantise:

```bash
.venv/bin/python train.py data/butterflies.parquet --variant h64s --pred v --qat_steps 5000 --qat_act
.venv/bin/python quantize.py runs/h64s-v-qata w8a8
```

To run the app on a CoreS3, copy in the quantised network and flash it with PlatformIO:

```bash
cp runs/h64s-v-qata/model_w8a8.espdl app/model/butterfly.espdl && cd app && pio run -t upload
```

## Built with

PyTorch for training, [ESP-PPQ](https://github.com/espressif/esp-ppq) to quantise and
export, and [ESP-DL](https://github.com/espressif/esp-dl) to run on the ESP32-S3.

## Licence

MIT. The butterfly images are CC0, from the Smithsonian.
