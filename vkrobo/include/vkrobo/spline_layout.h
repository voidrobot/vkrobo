// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace vkrobo {

// Matches upstream cpp_runtime/robot/include/curobo_robot_runtime/spline_layout.h:11-18
struct SplineLayout {
  std::int32_t num_knots = 0;
  std::int32_t degree = 0;
  std::int32_t interpolation_steps = 0;
  std::int32_t native_horizon = 0;
  std::int32_t padding = 0;
  std::int32_t reference_intervals = 0;
};

inline SplineLayout make_spline_layout(
    std::int32_t num_knots,
    std::int32_t degree = 3,
    std::int32_t interpolation_steps = 4) {
  SplineLayout layout;
  layout.num_knots = num_knots;
  layout.degree = degree;
  layout.interpolation_steps = interpolation_steps;
  const std::int32_t total_knots = num_knots + degree + 1;
  const std::int32_t horizon = total_knots * interpolation_steps;
  layout.native_horizon = horizon + 1;
  layout.padding = interpolation_steps;
  layout.reference_intervals = layout.native_horizon - 2 * layout.padding - 1;
  return layout;
}

}  // namespace vkrobo
