// Draws a butterfly from noise on the CoreS3: 10 DDIM steps of the 8-bit half-image
// network (runs/h64s-v-qata), the left half mirrored into the right. Tap for another.
// Serial: each finished butterfly is sent as hex (left half, RGB, row by row); send 's'
// for a screenshot (RGB565 hex, row by row).
#include <M5Unified.h>
#include <math.h>
#include "esp_timer.h"
#include "dl_model_base.hpp"

extern const uint8_t model_start[] asm("_binary_model_butterfly_espdl_start");

static const int H = 64, W = 32, STEPS = 10;
static const int IMG = 192;                          // the 64 x 64 butterfly, 3x, smoothed
static const int X0 = (320 - IMG) / 2, Y0 = 24;
static const int BAR_Y = Y0 + IMG + 8, BAR_H = 6;
static const uint16_t BG = 0x18E4;                   // rgb(30, 31, 36)
static const uint16_t DIM = 0x8C71, ACCENT = 0xFD20; // grey text, orange bar

static dl::Model *model;
static dl::TensorBase *in, *out;
static float x[H * W * 3], x0[H * W * 3];   // noisy image, and the clean guess
static M5Canvas canvas(&M5.Display);

static float alphas_bar(float t) {   // cosine schedule, as in train.py
  float c = cosf((t + 0.008f) / 1.008f * (float)M_PI / 2);
  return fmaxf(c * c, 1e-4f);
}

static float gauss() {   // Box-Muller
  double u1 = (esp_random() + 1.0) / 4294967297.0, u2 = esp_random() / 4294967296.0;
  return (float)(sqrt(-2 * log(u1)) * cos(2 * M_PI * u2));
}

static uint8_t to_byte(float v) {
  float p = (v + 1) * 127.5f;
  return p < 0 ? 0 : p > 255 ? 255 : (uint8_t)(p + 0.5f);
}

static void caption(const char *msg, int y, uint16_t colour) {
  M5.Display.fillRect(0, y - 10, 320, 20, BG);
  M5.Display.setTextColor(colour, BG);
  M5.Display.drawString(msg, 160, y);
}

static void bar(int done) {   // progress under the picture, done of STEPS
  int w = IMG * done / STEPS;
  M5.Display.fillRoundRect(X0, BAR_Y, IMG, BAR_H, BAR_H / 2, 0x3186);
  if (w > 0) M5.Display.fillRoundRect(X0, BAR_Y, w, BAR_H, BAR_H / 2, ACCENT);
}

static void show(const float *img) {   // the half, mirrored, scaled up 3x with bilinear smoothing
  static uint8_t rgb[H][2 * W][3];
  for (int r = 0; r < H; r++)
    for (int c = 0; c < W; c++)
      for (int k = 0; k < 3; k++)
        rgb[r][c][k] = rgb[r][2 * W - 1 - c][k] = to_byte(img[(r * W + c) * 3 + k]);
  for (int py = 0; py < IMG; py++) {
    float fy = fminf(fmaxf((py + 0.5f) / 3 - 0.5f, 0), H - 1.001f);
    int y0 = (int)fy;
    float dy = fy - y0;
    for (int px = 0; px < IMG; px++) {
      float fx = fminf(fmaxf((px + 0.5f) / 3 - 0.5f, 0), 2 * W - 1.001f);
      int x0 = (int)fx;
      float dx = fx - x0;
      uint8_t v[3];
      for (int k = 0; k < 3; k++) {
        float top = rgb[y0][x0][k] + (rgb[y0][x0 + 1][k] - rgb[y0][x0][k]) * dx;
        float bot = rgb[y0 + 1][x0][k] + (rgb[y0 + 1][x0 + 1][k] - rgb[y0 + 1][x0][k]) * dx;
        v[k] = (uint8_t)(top + (bot - top) * dy + 0.5f);
      }
      canvas.drawPixel(px, py, M5.Display.color565(v[0], v[1], v[2]));
    }
  }
  canvas.pushSprite(X0, Y0);
}

static void screenshot() {
  static uint16_t row[320];
  char hex[320 * 4 + 1];
  Serial.println("SCREEN 320 240");
  for (int y = 0; y < 240; y++) {
    M5.Display.readRect(0, y, 320, 1, row);
    for (int i = 0; i < 320; i++) sprintf(hex + 4 * i, "%04x", row[i]);
    Serial.println(hex);
  }
  Serial.println("END");
}

static void profile() {   // ESP-DL's time for each layer, one run
  auto info = model->get_module_info();
  uint32_t total = 0;
  Serial.println("PROFILE");
  for (auto &kv : info) {
    Serial.printf("%s\t%s\t%u\n", kv.first.c_str(), kv.second.type.c_str(), (unsigned)kv.second.latency);
    total += kv.second.latency;
  }
  Serial.printf("TOTAL\t%u\nEND\n", (unsigned)total);
  model->profile_memory();
}

static void poll_serial() {
  while (Serial.available()) {
    int c = Serial.read();
    if (c == 's') screenshot();
    if (c == 'p') profile();
  }
}

static void dump(const float *img) {
  Serial.println("IMG 64 32");
  char hex[W * 6 + 1];
  for (int r = 0; r < H; r++) {
    for (int i = 0; i < W * 3; i++) sprintf(hex + 2 * i, "%02x", to_byte(img[r * W * 3 + i]));
    Serial.println(hex);
  }
  Serial.println("END");
}

static void butterfly() {
  for (float &v : x) v = gauss();
  int8_t *qin = (int8_t *)in->get_element_ptr();
  int8_t *qout = (int8_t *)out->get_element_ptr();
  float sin_ = ldexpf(1.0f, -in->get_exponent()), sout = ldexpf(1.0f, out->get_exponent());
  caption("Drawing a butterfly from noise", 12, TFT_WHITE);
  M5.Display.fillRect(0, BAR_Y - 2, 320, 240 - BAR_Y + 2, BG);
  show(x);
  bar(0);
  int64_t start = esp_timer_get_time(), net = 0;
  for (int i = 0; i < STEPS; i++) {
    float t = 1.0f - (float)i / STEPS, tn = 1.0f - (float)(i + 1) / STEPS;
    float a = alphas_bar(t), an = alphas_bar(tn);
    for (int p = 0; p < H * W; p++) {   // NHWC: three colours, then the timestep
      for (int c = 0; c < 4; c++) {
        float v = c < 3 ? x[p * 3 + c] : t;
        int q = (int)lrintf(v * sin_);
        qin[p * 4 + c] = q < -128 ? -128 : q > 127 ? 127 : q;
      }
    }
    int64_t r0 = esp_timer_get_time();
    model->run(dl::RUNTIME_MODE_MULTI_CORE);
    net += esp_timer_get_time() - r0;
    float sa = sqrtf(a), sb = sqrtf(1 - a), san = sqrtf(an), sbn = sqrtf(1 - an);
    for (int k = 0; k < H * W * 3; k++) {   // v-prediction, DDIM step
      float v = qout[k] * sout;
      float c0 = fminf(1.0f, fmaxf(-1.0f, sa * x[k] - sb * v));
      float eps = (x[k] - sa * c0) / sb;
      x0[k] = c0;
      x[k] = san * c0 + sbn * eps;
    }
    show(x0);   // the guess shows the shape early; x stays static until the last steps
    bar(i + 1);
    poll_serial();
    vTaskDelay(1);
  }
  float secs = (esp_timer_get_time() - start) / 1e6f;
  char msg[64];
  caption("Tap for another", 12, TFT_WHITE);
  snprintf(msg, sizeof msg, "%d steps, %.0f seconds", STEPS, secs);
  M5.Display.fillRect(0, BAR_Y, 320, BAR_H, BG);
  caption(msg, BAR_Y + 6, DIM);
  Serial.printf("butterfly in %.1f s, network %.1f s, everything else %.1f s\n", secs, net / 1e6f, secs - net / 1e6f);
  dump(x);
}

void setup() {
  M5.begin();
  Serial.begin(115200);
  M5.Display.fillScreen(BG);
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.setTextDatum(middle_center);
  canvas.setPsram(true);
  canvas.setColorDepth(16);
  canvas.createSprite(IMG, IMG);
  caption("Loading...", 12, TFT_WHITE);
  model = new dl::Model((const char *)model_start, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 100 * 1024);   // feature maps in internal RAM
  in = model->get_inputs().begin()->second;
  out = model->get_outputs().begin()->second;
  butterfly();
}

void loop() {
  M5.update();
  poll_serial();
  if (M5.Touch.getDetail().wasPressed()) butterfly();
  delay(10);
}
