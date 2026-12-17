# `tests/ab/` — Python Live A/B Verification Suite

Isolated E2E algorithm & API A/B comparison suite covering all 15 service-robot runtime domains of `vkrobo`.

## Modes

- `VKROBO_AB_MODE=curobo_vs_vkrobo` (NVIDIA CUDA host / `vkrobo-isaac-ros:jazzy`):
  Runs **A = original `curobo` (CUDA)** vs **B = `vkrobo` (Vulkan)** on identical inputs and fails explicitly if `curobo` + CUDA is unavailable.
- `VKROBO_AB_MODE=cpu_vs_vulkan` (Host `vkrobo-dev:jazzy` or non-NVIDIA CI):
  Runs **A = `vkrobo` (CPU reference)** vs **B = `vkrobo` (Vulkan Compute)** on identical inputs.
- `VKROBO_AB_MODE=auto` (default): Uses `curobo_vs_vkrobo` when `curobo` + CUDA is available, otherwise `cpu_vs_vulkan`.

## Clean Removal After Development

This directory and `tests/golden/` are completely decoupled from `libvkrobo`, `python/vkrobo/`, and product unit tests (`tests/python/`, `vkrobo/tests/`):

```bash
rm -rf tests/ab tests/golden
cmake -S . -B build -DVKROBO_BUILD_GOLDEN_TESTS=OFF
```
