### Added
- **`cpu_xtensa`: a backend for the ESP32-S3, with an ESP-IDF component and
  two check firmwares in `ports/esp32s3/` (experimental).** It is
  `cpu_scalar` under a name of its own with four kernels of its own: an I2_S
  weight (BitNet b1.58) runs on int8 activations through a PIE kernel that
  reads the weight as stored, a dense F16 weight is copied once to int8 or
  FP32, `rmsnorm` sums in float, and attention over an FP32 KV cache takes
  four keys at a time. It asks for an FP32 KV cache. Apart from the PIE
  kernels it is portable C, so `BACKENDS="cpu_xtensa cpu_scalar"` builds
  and tests it on any host; its I2_S results are bit-identical to
  `cpu_x86`'s W2A8 kernel on 36 shapes. On an ESP32-S3-DevKitC-1 N16R8 the
  synthetic BitNet model of `bitnet_check` (2 layers, d 256) generates
  98.8 tokens/s from PSRAM and 53.7 from mapped flash, its logits within
  6e-7 of the host's. What was run on a board and what was only built:
  docs/ESP32S3.md.
