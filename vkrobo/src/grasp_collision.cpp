// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/grasp_collision.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vkrobo {

namespace {

constexpr float kDisabledSphereRadius = -100.0f;

bool is_single_bit(std::uint32_t v) noexcept {
  return v != 0u && (v & (v - 1u)) == 0u;
}

bool normalize_quat_wxyz(const float* q, double out[4]) noexcept {
  double n2 = 0.0;
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(q[i])) return false;
    const double v = static_cast<double>(q[i]);
    n2 += v * v;
  }
  if (!(n2 > 0.0) || !std::isfinite(n2)) return false;
  const double inv = 1.0 / std::sqrt(n2);
  for (int i = 0; i < 4; ++i) out[i] = static_cast<double>(q[i]) * inv;
  return true;
}

std::array<double, 3> rotated_axis(const double q[4], int axis) noexcept {
  double vx = (axis == 0) ? 1.0 : 0.0;
  double vy = (axis == 1) ? 1.0 : 0.0;
  double vz = (axis == 2) ? 1.0 : 0.0;
  const double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
  const double tx = 2.0 * (qy * vz - qz * vy);
  const double ty = 2.0 * (qz * vx - qx * vz);
  const double tz = 2.0 * (qx * vy - qy * vx);
  return {
      vx + qw * tx + (qy * tz - qz * ty),
      vy + qw * ty + (qz * tx - qx * tz),
      vz + qw * tz + (qx * ty - qy * tx),
  };
}

std::array<double, 3> world_axis(int axis) noexcept {
  return {
      (axis == 0) ? 1.0 : 0.0,
      (axis == 1) ? 1.0 : 0.0,
      (axis == 2) ? 1.0 : 0.0,
  };
}

}  // namespace

PrepareGraspPosesResult prepare_grasp_poses(const PrepareGraspPosesParams& params) {
  PrepareGraspPosesResult out;
  if (params.grasp_positions == nullptr || params.grasp_quaternions == nullptr ||
      params.goal_indices == nullptr || params.num_tools <= 0 || params.num_grasps <= 0 ||
      params.selected_seed < 0 || !std::isfinite(params.approach_offset) ||
      !std::isfinite(params.lift_offset)) {
    return out;
  }

  const std::int32_t goal =
      params.goal_indices[static_cast<std::size_t>(params.selected_seed) *
                          static_cast<std::size_t>(params.num_tools)];
  if (goal < 0 || goal >= params.num_grasps) {
    return out;
  }

  const std::size_t T = static_cast<std::size_t>(params.num_tools);
  const std::size_t G = static_cast<std::size_t>(params.num_grasps);
  out.selected_positions.assign(T * 3u, 0.0f);
  out.selected_quaternions.assign(T * 4u, 0.0f);
  out.approach_positions.assign(T * 3u, 0.0f);
  out.approach_quaternions.assign(T * 4u, 0.0f);
  out.lift_positions.assign(T * 3u, 0.0f);
  out.lift_quaternions.assign(T * 4u, 0.0f);

  const int app_axis = static_cast<int>(params.approach_axis);
  const int lift_axis = static_cast<int>(params.lift_axis);

  for (std::size_t t = 0; t < T; ++t) {
    const std::size_t p_off = (t * G + static_cast<std::size_t>(goal)) * 3u;
    const std::size_t q_off = (t * G + static_cast<std::size_t>(goal)) * 4u;
    const float* p = params.grasp_positions + p_off;
    const float* q = params.grasp_quaternions + q_off;

    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
      out.valid = false;
      out.selected_index = -1;
      return out;
    }
    double qn[4];
    if (!normalize_quat_wxyz(q, qn)) {
      out.valid = false;
      out.selected_index = -1;
      return out;
    }

    const auto da = params.approach_in_tool_frame ? rotated_axis(qn, app_axis) : world_axis(app_axis);
    const auto dl = params.lift_in_tool_frame ? rotated_axis(qn, lift_axis) : world_axis(lift_axis);

    for (std::size_t c = 0; c < 3u; ++c) {
      out.selected_positions[t * 3u + c] = p[c];
      out.approach_positions[t * 3u + c] =
          static_cast<float>(static_cast<double>(p[c]) + static_cast<double>(params.approach_offset) * da[c]);
      out.lift_positions[t * 3u + c] =
          static_cast<float>(static_cast<double>(p[c]) + static_cast<double>(params.lift_offset) * dl[c]);
    }
    for (std::size_t c = 0; c < 4u; ++c) {
      out.selected_quaternions[t * 4u + c] = q[c];
      out.approach_quaternions[t * 4u + c] = q[c];
      out.lift_quaternions[t * 4u + c] = q[c];
    }
  }

  out.selected_index = goal;
  out.valid = true;
  return out;
}

bool fit_grasp_attachment_spheres(
    const float* target_points,
    std::int32_t count,
    const float* tool_position,
    const float* tool_quaternion_wxyz,
    float voxel_radius,
    std::vector<float>& out_spheres_32x4) {
  if (target_points == nullptr || count <= 0 || tool_position == nullptr ||
      tool_quaternion_wxyz == nullptr || !std::isfinite(voxel_radius) || voxel_radius < 0.0f) {
    return false;
  }
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(tool_position[c])) return false;
  }
  double qn[4];
  if (!normalize_quat_wxyz(tool_quaternion_wxyz, qn)) return false;

  const auto ax = rotated_axis(qn, 0);
  const auto ay = rotated_axis(qn, 1);
  const auto az = rotated_axis(qn, 2);

  double bmin[3] = {
      std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity()};
  double bmax[3] = {
      -std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity()};

  for (std::int32_t i = 0; i < count; ++i) {
    const float* pt = target_points + static_cast<std::size_t>(i) * 3u;
    if (!std::isfinite(pt[0]) || !std::isfinite(pt[1]) || !std::isfinite(pt[2])) {
      return false;
    }
    const double dx = static_cast<double>(pt[0]) - static_cast<double>(tool_position[0]);
    const double dy = static_cast<double>(pt[1]) - static_cast<double>(tool_position[1]);
    const double dz = static_cast<double>(pt[2]) - static_cast<double>(tool_position[2]);

    const double lx = dx * ax[0] + dy * ax[1] + dz * ax[2];
    const double ly = dx * ay[0] + dy * ay[1] + dz * ay[2];
    const double lz = dx * az[0] + dy * az[1] + dz * az[2];
    if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz)) return false;

    bmin[0] = std::min(bmin[0], lx);
    bmin[1] = std::min(bmin[1], ly);
    bmin[2] = std::min(bmin[2], lz);
    bmax[0] = std::max(bmax[0], lx);
    bmax[1] = std::max(bmax[1], ly);
    bmax[2] = std::max(bmax[2], lz);
  }

  constexpr int kCells[3] = {4, 4, 2};
  double pitch[3];
  for (int a = 0; a < 3; ++a) {
    pitch[a] = std::max(bmax[a] - bmin[a], 1.0e-6) / static_cast<double>(kCells[a]);
  }
  const float radius = static_cast<float>(
      0.5 * std::sqrt(pitch[0] * pitch[0] + pitch[1] * pitch[1] + pitch[2] * pitch[2]) +
      static_cast<double>(voxel_radius));

  out_spheres_32x4.assign(32u * 4u, 0.0f);
  for (int tid = 0; tid < 32; ++tid) {
    const int ix = tid / 8;
    const int iy = (tid / 2) % 4;
    const int iz = tid % 2;
    out_spheres_32x4[static_cast<std::size_t>(tid) * 4u + 0u] =
        static_cast<float>(bmin[0] + (static_cast<double>(ix) + 0.5) * pitch[0]);
    out_spheres_32x4[static_cast<std::size_t>(tid) * 4u + 1u] =
        static_cast<float>(bmin[1] + (static_cast<double>(iy) + 0.5) * pitch[1]);
    out_spheres_32x4[static_cast<std::size_t>(tid) * 4u + 2u] =
        static_cast<float>(bmin[2] + (static_cast<double>(iz) + 0.5) * pitch[2]);
    out_spheres_32x4[static_cast<std::size_t>(tid) * 4u + 3u] = radius;
  }
  return true;
}

GraspCollisionScope::GraspCollisionScope(
    SharedRobotModel& model,
    const GraspCollisionPolicy& policy)
    : model_(model), policy_(policy) {
  if (!policy_.enabled) return;

  if (!is_single_bit(policy_.full_layer) || !is_single_bit(policy_.without_target_layer)) {
    throw std::invalid_argument("GraspCollisionPolicy: full_layer and without_target_layer must be single bits");
  }
  if ((policy_.full_layer & policy_.without_target_layer) != 0u ||
      (policy_.common_layers & (policy_.full_layer | policy_.without_target_layer)) != 0u) {
    throw std::invalid_argument("GraspCollisionPolicy: overlapping collision layers");
  }
  if (policy_.contact_layer != 0u) {
    const std::uint32_t used = policy_.common_layers | policy_.full_layer |
                               (policy_.target_points != nullptr ? policy_.without_target_layer : 0u);
    if (!is_single_bit(policy_.contact_layer) || (policy_.contact_layer & used) != 0u) {
      throw std::invalid_argument("GraspCollisionPolicy: invalid or overlapping contact_layer");
    }
  }
  if (policy_.target_points == nullptr) {
    if (policy_.contact_layer == 0u || policy_.target_point_count != 0) {
      throw std::invalid_argument(
          "GraspCollisionPolicy: null target_points requires non-zero contact_layer and target_point_count == 0");
    }
  } else {
    if (policy_.target_point_count <= 0) {
      throw std::invalid_argument("GraspCollisionPolicy: target_point_count must be > 0");
    }
  }
  if (!std::isfinite(policy_.target_voxel_radius) || policy_.target_voxel_radius < 0.0f) {
    throw std::invalid_argument("GraspCollisionPolicy: target_voxel_radius must be finite >= 0");
  }
  if (policy_.contact_links.empty()) {
    throw std::invalid_argument("GraspCollisionPolicy: contact_links must not be empty");
  }
  if (policy_.target_points != nullptr) {
    if (model_.attachment_sphere_capacity(policy_.attachment_link) != 32) {
      throw std::invalid_argument(
          "GraspCollisionPolicy: attachment_link must have exactly 32 sphere slots");
    }
  }
  for (const auto& link : policy_.contact_links) {
    if (link == policy_.attachment_link) {
      throw std::invalid_argument("GraspCollisionPolicy: contact_links cannot include attachment_link");
    }
    (void)model_.link_sphere_slots(link);
  }

  saved_spheres_ = model_.link_spheres();
  saved_masks_ = model_.sphere_collision_mask();
  active_ = true;

  if (policy_.target_points != nullptr) {
    try {
      std::vector<float> spheres = model_.link_spheres();
      const auto& slots = model_.link_sphere_slots(policy_.attachment_link);
      for (const std::int32_t slot : slots) {
        spheres[static_cast<std::size_t>(slot) * 4u + 3u] = kDisabledSphereRadius;
      }
      model_.set_link_spheres_raw(spheres);
    } catch (...) {
      restore();
      throw;
    }
  }
}

GraspCollisionScope::~GraspCollisionScope() {
  try {
    restore();
  } catch (...) {
  }
}

void GraspCollisionScope::set_phase(GraspCollisionPhase phase) {
  if (!active_ || restored_) return;
  const std::uint32_t base_mask =
      policy_.common_layers |
      ((phase == GraspCollisionPhase::kLift && policy_.target_points != nullptr)
           ? policy_.without_target_layer
           : policy_.full_layer);
  model_.set_collision_mask(base_mask);

  const bool override_contact =
      (phase == GraspCollisionPhase::kGrasp) ||
      (phase == GraspCollisionPhase::kLift && policy_.contact_layer != 0u);
  if (override_contact) {
    const std::uint32_t contact_mask =
        (policy_.contact_layer != 0u)
            ? policy_.contact_layer
            : (policy_.common_layers | policy_.without_target_layer);
    for (const auto& link : policy_.contact_links) {
      model_.set_link_collision_mask(link, contact_mask);
    }
  }
}

void GraspCollisionScope::activate_lift(
    const float* tool_position,
    const float* tool_quaternion_wxyz) {
  if (!active_ || restored_) return;
  if (policy_.target_points == nullptr) {
    set_phase(GraspCollisionPhase::kLift);
    return;
  }

  std::vector<float> fitted;
  if (!fit_grasp_attachment_spheres(
          policy_.target_points,
          policy_.target_point_count,
          tool_position,
          tool_quaternion_wxyz,
          policy_.target_voxel_radius,
          fitted)) {
    throw std::invalid_argument("GraspCollisionScope::activate_lift: non-finite pose or target points");
  }

  std::vector<float> spheres = model_.link_spheres();
  const auto& slots = model_.link_sphere_slots(policy_.attachment_link);
  for (std::size_t i = 0; i < 32u; ++i) {
    const std::size_t dst = static_cast<std::size_t>(slots[i]) * 4u;
    for (std::size_t c = 0; c < 4u; ++c) {
      spheres[dst + c] = fitted[i * 4u + c];
    }
  }
  model_.set_link_spheres_raw(spheres);
  set_phase(GraspCollisionPhase::kLift);
}

void GraspCollisionScope::restore() {
  if (!active_ || restored_) return;
  restored_ = true;
  model_.set_raw_spheres_and_masks(saved_spheres_, saved_masks_);
}

}  // namespace vkrobo
