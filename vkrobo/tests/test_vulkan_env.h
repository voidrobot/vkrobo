#pragma once

#include <cstdlib>
#include <cstring>

namespace vkrobo_test {

// Defaults to true so host CI/validation runs always enforce VK_LAYER_KHRONOS_validation.
// Set VKROBO_VULKAN_VALIDATION=0 explicitly on embedded targets without validation layers.
inline bool enable_vulkan_validation() {
  const char* env = std::getenv("VKROBO_VULKAN_VALIDATION");
  return !(env != nullptr && std::strcmp(env, "0") == 0);
}

}  // namespace vkrobo_test
