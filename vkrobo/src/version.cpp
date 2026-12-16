// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/version.h"

namespace vkrobo {

Version library_version() noexcept {
  return Version{0u, 1u, 0u};
}

bool vulkan_backend_compiled() noexcept {
#if defined(VKROBO_HAS_VULKAN) && VKROBO_HAS_VULKAN
  return true;
#else
  return false;
#endif
}

}  // namespace vkrobo
