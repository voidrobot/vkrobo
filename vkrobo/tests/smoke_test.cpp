// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>

#include "vkrobo/target_limits.h"
#include "vkrobo/version.h"

int main() {
  const auto ver = vkrobo::library_version();
  if (ver.major != 0u || ver.minor != 1u || ver.patch != 0u) {
    std::fprintf(stderr, "Unexpected library version: %u.%u.%u\n",
                 ver.major, ver.minor, ver.patch);
    return 1;
  }
  static_assert(vkrobo::TargetLimits::kMaxComputeSharedMemoryBytes == 32768u);
  static_assert(vkrobo::TargetLimits::kSubgroupSize == 128u);
  static_assert(!vkrobo::TargetLimits::kHasShaderAtomicFloat);
  static_assert(!vkrobo::TargetLimits::kHas8BitStorage);
  std::printf("vkrobo %u.%u.%u (vulkan_compiled=%d)\n",
              ver.major, ver.minor, ver.patch,
              vkrobo::vulkan_backend_compiled() ? 1 : 0);
  return 0;
}
