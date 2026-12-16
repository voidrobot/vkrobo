// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <vector>

#include "vkrobo/attachment.h"

namespace vkrobo {

// Matches upstream sphere_fit.h:13-38
struct SphereFitConfig {
  std::int32_t num_spheres = 8;
  float minimum_radius = 0.0f;
};

struct SphereFitResult {
  std::vector<CollisionSphere> spheres;
  std::int32_t candidate_count = 0;
  float voxel_pitch = 0.0f;
};

// Deterministic CPU voxel-volume inscribed sphere fitting for a closed watertight triangle mesh.
// Operates in mesh-local frame (mesh.pose is intentionally not applied).
SphereFitResult fit_spheres_to_mesh(const Mesh& mesh, const SphereFitConfig& config = {});

}  // namespace vkrobo
