// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace vkrobo {

struct Version {
  std::uint32_t major;
  std::uint32_t minor;
  std::uint32_t patch;
};

Version library_version() noexcept;
bool vulkan_backend_compiled() noexcept;

}  // namespace vkrobo
