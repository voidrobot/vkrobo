// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 rrt_runtime.cpp, kernel_rrt_runtime.py,
// rrt_tree_kernel.py, and rrt_path_shortcut.py.
#include "vkrobo/rrt.h"
#include "vkrobo/halton_utils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vkrobo {

namespace {

// Matches upstream rrt_runtime.cpp:28 (MAX_RRT_PLANS = 128).
constexpr std::int32_t kMaxRrtPlans = 128;

bool scene_has_obstacles(const SceneRuntime* scene) noexcept {
  if (scene == nullptr) return false;
  const auto& d = scene->data();
  return !d.cuboids.empty() || !d.capsules.empty() || !d.cylinders.empty() || !d.voxel_grids.empty();
}

struct RrtTree {
  std::vector<float> nodes;         // [plans * max_nodes * dof]
  std::vector<std::int32_t> parent; // [plans * max_nodes]
  std::vector<std::int32_t> count;  // [plans]
};

}  // namespace

RrtPlanner::RrtPlanner(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    const RrtConfig& config,
    const SceneRuntime* scene)
    : model_(std::make_shared<SharedRobotModel>(artifact, &backend)),
      backend_(backend),
      config_(config),
      scene_(scene) {
  init_sampler_and_validate();
}

RrtPlanner::RrtPlanner(
    std::shared_ptr<SharedRobotModel> shared_model,
    ComputeBackend& backend,
    const RrtConfig& config,
    const SceneRuntime* scene)
    : model_(std::move(shared_model)),
      backend_(backend),
      config_(config),
      scene_(scene) {
  if (model_ == nullptr) {
    throw std::invalid_argument("RrtPlanner: shared_model must not be null");
  }
  init_sampler_and_validate();
}

void RrtPlanner::init_sampler_and_validate() {
  if (!std::isfinite(config_.collision_activation_distance) ||
      config_.collision_activation_distance < 0.0f) {
    throw std::invalid_argument("RrtPlanner: collision_activation_distance must be finite >= 0");
  }
  if (config_.max_iterations <= 0) {
    throw std::invalid_argument("RrtPlanner: max_iterations must be > 0");
  }
  if (config_.max_plans <= 0 || config_.max_plans > kMaxRrtPlans) {
    throw std::invalid_argument("RrtPlanner: max_plans must be in [1, 128]");
  }
  if (config_.samples_per_iteration <= 0 || config_.samples_per_iteration > 256) {
    throw std::invalid_argument("RrtPlanner: samples_per_iteration must be in [1, 256]");
  }
  if (config_.max_nodes_per_tree < 2) {
    throw std::invalid_argument("RrtPlanner: max_nodes_per_tree must be >= 2");
  }
  if (config_.max_path_nodes < 2) {
    throw std::invalid_argument("RrtPlanner: max_path_nodes must be >= 2");
  }
  if (config_.fixed_steer_steps < 3) {
    throw std::invalid_argument("RrtPlanner: fixed_steer_steps must be >= 3");
  }
  if (config_.direct_steer_steps < 2) {
    throw std::invalid_argument("RrtPlanner: direct_steer_steps must be >= 2");
  }
  if (config_.shortcut_path_capacity < 3) {
    throw std::invalid_argument("RrtPlanner: shortcut_path_capacity must be >= 3");
  }
  if (config_.shortcut_state_capacity < 2) {
    throw std::invalid_argument("RrtPlanner: shortcut_state_capacity must be >= 2");
  }
  if (config_.sample_buffer_size <= 0 ||
      config_.sample_buffer_size > std::numeric_limits<std::int32_t>::max() / 2) {
    throw std::invalid_argument("RrtPlanner: sample_buffer_size must be in [1, INT32_MAX / 2]");
  }
  if (static_cast<std::int64_t>(config_.sample_buffer_size) * 2 <
      static_cast<std::int64_t>(config_.max_plans) * config_.samples_per_iteration) {
    throw std::invalid_argument(
        "RrtPlanner: 2 * sample_buffer_size must be >= max_plans * samples_per_iteration");
  }
  if (!std::isfinite(config_.cspace_resolution) || config_.cspace_resolution <= 0.0f) {
    throw std::invalid_argument("RrtPlanner: cspace_resolution must be finite > 0");
  }
  if (!std::isfinite(config_.max_extension_distance) || config_.max_extension_distance < 0.0f) {
    throw std::invalid_argument("RrtPlanner: max_extension_distance must be finite >= 0 (0 = auto)");
  }
  if (!std::isfinite(config_.similarity_threshold) || config_.similarity_threshold < 0.0f) {
    throw std::invalid_argument("RrtPlanner: similarity_threshold must be finite >= 0");
  }
  const RobotArtifact& art = model_->artifact();
  const std::int32_t D = art.num_dof;
  if (D <= 0 || art.joint_position_bounds.size() != static_cast<std::size_t>(2 * D)) {
    throw std::runtime_error("RrtPlanner: robot artifact missing DOF or joint_position_bounds");
  }
  if (!config_.distance_weight.empty()) {
    if (config_.distance_weight.size() != static_cast<std::size_t>(D)) {
      throw std::invalid_argument("RrtPlanner: distance_weight size must match num_dof");
    }
    for (float w : config_.distance_weight) {
      if (!std::isfinite(w) || w <= 0.0f) {
        throw std::invalid_argument("RrtPlanner: distance_weight entries must be finite > 0");
      }
    }
  }
  if (config_.check_effort_limits &&
      (!art.has_dynamics || art.joint_effort_bounds.size() != static_cast<std::size_t>(2 * D))) {
    throw std::runtime_error("RrtPlanner: check_effort_limits requires dynamics and effort bounds");
  }

  info_.num_dof = D;
  info_.samples_per_iteration = config_.samples_per_iteration;
  info_.max_iterations = config_.max_iterations;
  info_.max_nodes_per_tree = config_.max_nodes_per_tree;
  info_.max_path_nodes = config_.max_path_nodes;
  info_.max_plans = config_.max_plans;

  sample_buffer_size_ = config_.sample_buffer_size;
  storage_rows_ = sample_buffer_size_ * 2;
  max_extension_distance_ =
      (config_.max_extension_distance > 0.0f)
          ? config_.max_extension_distance
          : static_cast<float>(config_.fixed_steer_steps - 2) * config_.cspace_resolution;

  if (!config_.distance_weight.empty()) {
    distance_weight_ = config_.distance_weight;
  } else {
    distance_weight_.assign(static_cast<std::size_t>(D), 1.0f);
  }

  // Precompute deterministic Halton sample buffer across joint bounds (no 16-DoF cap).
  const std::vector<int> primes = generate_primes(D);
  halton_samples_.resize(static_cast<std::size_t>(storage_rows_) * D, 0.0f);
  const float* lo = art.joint_position_bounds.data();
  const float* hi = art.joint_position_bounds.data() + D;
  for (std::int32_t r = 0; r < storage_rows_; ++r) {
    for (std::int32_t j = 0; j < D; ++j) {
      const float u = halton_radical_inverse(r + 1, primes[static_cast<std::size_t>(j)]);
      halton_samples_[static_cast<std::size_t>(r) * D + j] = lo[j] + u * (hi[j] - lo[j]);
    }
  }
  reset_seed();
}

void RrtPlanner::reset_seed() noexcept {
  sample_cursor_ = 0;
  large_sample_cursor_ = 0;
}

std::int32_t RrtPlanner::attachment_sphere_capacity(const std::string& link_name) const {
  return model_->attachment_sphere_capacity(link_name);
}

void RrtPlanner::attach_object(const SphereAttachment& attachment) {
  model_->attach_object(attachment);
}

void RrtPlanner::detach_object(const std::string& link_name) {
  model_->detach_object(link_name);
}

void RrtPlanner::set_link_collision_mask(const std::string& link_name, std::uint32_t layers) {
  model_->set_link_collision_mask(link_name, layers);
}

void RrtPlanner::set_link_collision_enabled(const std::string& link_name, bool enabled) {
  model_->set_link_collision_enabled(link_name, enabled);
}

void RrtPlanner::update_link_inertial(const LinkInertialUpdate& update) {
  model_->update_link_inertial(update);
}

void RrtPlanner::update_links_inertial(const LinkInertialUpdates& updates) {
  model_->update_links_inertial(updates);
}

bool RrtPlanner::evaluate_states(
    const std::vector<float>& positions,
    std::int32_t count,
    std::vector<std::uint8_t>& feasible_out,
    std::string& error_out) const {
  const RobotArtifact& art = model_->artifact();
  const std::int32_t D = art.num_dof;
  feasible_out.assign(static_cast<std::size_t>(count), 1u);
  if (count <= 0) return true;

  const float* lo = art.joint_position_bounds.data();
  const float* hi = art.joint_position_bounds.data() + D;
  for (std::int32_t i = 0; i < count; ++i) {
    for (std::int32_t j = 0; j < D; ++j) {
      const float q = positions[static_cast<std::size_t>(i) * D + j];
      if (!std::isfinite(q) || q < lo[j] || q > hi[j]) {
        feasible_out[static_cast<std::size_t>(i)] = 0u;
        break;
      }
    }
  }

  // Clamp non-finite positions only when passing to FK so backend never sees NaNs on masked rows.
  std::vector<float> safe_q = positions;
  for (std::size_t k = 0; k < safe_q.size(); ++k) {
    if (!std::isfinite(safe_q[k])) safe_q[k] = 0.0f;
  }

  KinematicsOutput fk{};
  if (!backend_.compute_kinematics(safe_q, count, fk, error_out)) return false;

  if (config_.check_self_collision && art.num_self_collision_pairs > 0) {
    SelfCollisionOutput sc{};
    if (!backend_.compute_self_collision(fk.robot_spheres, count, 1.0f, SelfCollisionMode::kSum, sc, error_out)) {
      return false;
    }
    for (std::int32_t i = 0; i < count; ++i) {
      if (!std::isfinite(sc.distances[static_cast<std::size_t>(i)]) ||
          sc.distances[static_cast<std::size_t>(i)] > 0.0f) {
        feasible_out[static_cast<std::size_t>(i)] = 0u;
      }
    }
  }

  if (scene_has_obstacles(scene_)) {
    SceneCollisionOptions opt{};
    opt.sum_distance = true;
    opt.accumulate = false;
    opt.sphere_collision_mask = model_->sphere_collision_mask();
    SceneCollisionOutput wc{};
    if (!backend_.compute_scene_collision(
            fk.robot_spheres, count, *scene_, 1.0f, config_.collision_activation_distance, opt, wc, error_out)) {
      return false;
    }
    for (std::int32_t i = 0; i < count; ++i) {
      if (!std::isfinite(wc.distances[static_cast<std::size_t>(i)]) ||
          wc.distances[static_cast<std::size_t>(i)] > 0.0f) {
        feasible_out[static_cast<std::size_t>(i)] = 0u;
      }
    }
  }

  if (config_.check_effort_limits) {
    std::vector<float> zeros(static_cast<std::size_t>(count) * D, 0.0f);
    RneaOutput rnea{};
    if (!backend_.compute_rnea_forward(safe_q, zeros, zeros, count, false, nullptr, rnea, error_out)) {
      return false;
    }
    const float* elo = art.joint_effort_bounds.data();
    const float* ehi = art.joint_effort_bounds.data() + D;
    for (std::int32_t i = 0; i < count; ++i) {
      if (feasible_out[static_cast<std::size_t>(i)] == 0u) continue;
      for (std::int32_t j = 0; j < D; ++j) {
        const float tau = rnea.tau[static_cast<std::size_t>(i) * D + j];
        if (!std::isfinite(tau) || tau < elo[j] || tau > ehi[j]) {
          feasible_out[static_cast<std::size_t>(i)] = 0u;
          break;
        }
      }
    }
  }

  return true;
}

bool RrtPlanner::plan(const RrtRequest& req, std::string& error_out) const {
  if (req.start_position == nullptr || req.goal_position == nullptr || req.path == nullptr ||
      req.path_count == nullptr || req.success == nullptr || req.iterations == nullptr) {
    error_out = "RrtPlanner::plan: null required pointer";
    return false;
  }
  if (req.num_plans <= 0 || req.num_plans > config_.max_plans) {
    error_out = "RrtPlanner::plan: num_plans out of range";
    return false;
  }

  const std::int32_t P = req.num_plans;
  const std::int32_t D = info_.num_dof;
  const std::int32_t N_tree = info_.max_nodes_per_tree;
  const std::int32_t N_path = info_.max_path_nodes;
  const std::int32_t S_iter = info_.samples_per_iteration;

  // Clear outputs
  for (std::int32_t p = 0; p < P; ++p) {
    req.success[p] = 0u;
    req.path_count[p] = 0;
    req.iterations[p] = 0;
  }

  std::vector<std::uint8_t> requested(static_cast<std::size_t>(P), 1u);
  bool any_requested = false;
  for (std::int32_t p = 0; p < P; ++p) {
    requested[static_cast<std::size_t>(p)] =
        (req.plan_valid == nullptr || req.plan_valid[p] != 0u) ? 1u : 0u;
    if (requested[static_cast<std::size_t>(p)] != 0u) any_requested = true;
  }
  if (!any_requested) return true;

  // Initialize start and goal trees
  RrtTree start_tree;
  start_tree.nodes.assign(static_cast<std::size_t>(P) * N_tree * D, 0.0f);
  start_tree.parent.assign(static_cast<std::size_t>(P) * N_tree, -1);
  start_tree.count.assign(static_cast<std::size_t>(P), 1);

  RrtTree goal_tree;
  goal_tree.nodes.assign(static_cast<std::size_t>(P) * N_tree * D, 0.0f);
  goal_tree.parent.assign(static_cast<std::size_t>(P) * N_tree, -1);
  goal_tree.count.assign(static_cast<std::size_t>(P), 1);

  for (std::int32_t p = 0; p < P; ++p) {
    std::copy_n(
        req.start_position + static_cast<std::size_t>(p) * D,
        D,
        start_tree.nodes.data() + static_cast<std::size_t>(p) * N_tree * D);
    std::copy_n(
        req.goal_position + static_cast<std::size_t>(p) * D,
        D,
        goal_tree.nodes.data() + static_cast<std::size_t>(p) * N_tree * D);
  }

  // --- Stage 1: Direct Connection (forward: start->goal, reverse: goal->start) ---
  // Unbounded by max_extension_distance (matches kernel_rrt_runtime.py:243-368).
  const std::int32_t num_direct_edges = 2 * P;
  float global_wmax = 0.0f;
  for (std::int32_t p = 0; p < P; ++p) {
    if (requested[static_cast<std::size_t>(p)] == 0u) continue;
    for (std::int32_t j = 0; j < D; ++j) {
      const float diff = std::abs(
          req.goal_position[static_cast<std::size_t>(p) * D + j] -
          req.start_position[static_cast<std::size_t>(p) * D + j]);
      if (std::isfinite(diff)) {
        global_wmax = std::max(global_wmax, diff * distance_weight_[static_cast<std::size_t>(j)]);
      }
    }
  }
  const double raw_direct = std::ceil(static_cast<double>(global_wmax) / static_cast<double>(config_.cspace_resolution)) + 1.0;
  const std::int32_t direct_count =
      (!std::isfinite(raw_direct) || raw_direct >= static_cast<double>(config_.direct_steer_steps))
          ? config_.direct_steer_steps
          : std::max<std::int32_t>(2, static_cast<std::int32_t>(raw_direct));

  std::vector<float> direct_states(
      static_cast<std::size_t>(num_direct_edges) * direct_count * D, 0.0f);
  for (std::int32_t p = 0; p < P; ++p) {
    const float* sp = req.start_position + static_cast<std::size_t>(p) * D;
    const float* gp = req.goal_position + static_cast<std::size_t>(p) * D;
    for (std::int32_t s = 0; s < direct_count; ++s) {
      const float alpha = std::min(static_cast<float>(s) / static_cast<float>(direct_count - 1), 1.0f);
      float* fwd = direct_states.data() + (static_cast<std::size_t>(p) * direct_count + s) * D;
      float* rev = direct_states.data() + (static_cast<std::size_t>(P + p) * direct_count + s) * D;
      for (std::int32_t j = 0; j < D; ++j) {
        fwd[j] = sp[j] + alpha * (gp[j] - sp[j]);
        rev[j] = gp[j] + alpha * (sp[j] - gp[j]);
      }
    }
  }

  std::vector<std::uint8_t> direct_feas;
  if (!evaluate_states(direct_states, num_direct_edges * direct_count, direct_feas, error_out)) {
    return false;
  }

  std::vector<std::uint8_t> active(static_cast<std::size_t>(P), 0u);
  std::vector<std::uint8_t> direct_reached(static_cast<std::size_t>(P), 0u);
  bool any_active = false;
  bool any_direct = false;

  for (std::int32_t p = 0; p < P; ++p) {
    const bool start_ok = direct_feas[static_cast<std::size_t>(p) * direct_count] != 0u;
    const bool goal_ok = direct_feas[static_cast<std::size_t>(P + p) * direct_count] != 0u;
    active[static_cast<std::size_t>(p)] =
        (requested[static_cast<std::size_t>(p)] != 0u && start_ok && goal_ok) ? 1u : 0u;
    if (active[static_cast<std::size_t>(p)] == 0u) continue;
    any_active = true;

    // Forward edge reduction
    std::int32_t first_bad_fwd = direct_count;
    for (std::int32_t s = 0; s < direct_count; ++s) {
      if (direct_feas[static_cast<std::size_t>(p) * direct_count + s] == 0u) {
        first_bad_fwd = s;
        break;
      }
    }
    if (first_bad_fwd == direct_count) {
      direct_reached[static_cast<std::size_t>(p)] = 1u;
      any_direct = true;
    } else {
      const std::int32_t ep_idx = std::max(first_bad_fwd - 1, 0);
      const float* ep = direct_states.data() + (static_cast<std::size_t>(p) * direct_count + ep_idx) * D;
      const float* sp = req.start_position + static_cast<std::size_t>(p) * D;
      float wprog = 0.0f;
      for (std::int32_t j = 0; j < D; ++j) {
        wprog = std::max(wprog, std::abs(ep[j] - sp[j]) * distance_weight_[static_cast<std::size_t>(j)]);
      }
      if (wprog > config_.similarity_threshold && start_tree.count[static_cast<std::size_t>(p)] < N_tree) {
        const std::int32_t slot = start_tree.count[static_cast<std::size_t>(p)]++;
        std::copy_n(ep, D, start_tree.nodes.data() + (static_cast<std::size_t>(p) * N_tree + slot) * D);
        start_tree.parent[static_cast<std::size_t>(p) * N_tree + slot] = 0;
      }
    }

    // Reverse edge reduction
    std::int32_t first_bad_rev = direct_count;
    for (std::int32_t s = 0; s < direct_count; ++s) {
      if (direct_feas[static_cast<std::size_t>(P + p) * direct_count + s] == 0u) {
        first_bad_rev = s;
        break;
      }
    }
    if (first_bad_rev != direct_count) {
      const std::int32_t ep_idx = std::max(first_bad_rev - 1, 0);
      const float* ep = direct_states.data() + (static_cast<std::size_t>(P + p) * direct_count + ep_idx) * D;
      const float* gp = req.goal_position + static_cast<std::size_t>(p) * D;
      float wprog = 0.0f;
      for (std::int32_t j = 0; j < D; ++j) {
        wprog = std::max(wprog, std::abs(ep[j] - gp[j]) * distance_weight_[static_cast<std::size_t>(j)]);
      }
      if (wprog > config_.similarity_threshold && goal_tree.count[static_cast<std::size_t>(p)] < N_tree) {
        const std::int32_t slot = goal_tree.count[static_cast<std::size_t>(p)]++;
        std::copy_n(ep, D, goal_tree.nodes.data() + (static_cast<std::size_t>(p) * N_tree + slot) * D);
        goal_tree.parent[static_cast<std::size_t>(p) * N_tree + slot] = 0;
      }
    }
  }

  if (!any_active) return true;

  if (any_direct) {
    for (std::int32_t p = 0; p < P; ++p) {
      if (direct_reached[static_cast<std::size_t>(p)] == 0u) continue;
      float* dst = req.path + static_cast<std::size_t>(p) * N_path * D;
      std::copy_n(req.start_position + static_cast<std::size_t>(p) * D, D, dst);
      std::copy_n(req.goal_position + static_cast<std::size_t>(p) * D, D, dst + D);
      req.path_count[p] = 2;
      req.success[p] = 1u;
      req.iterations[p] = 0;
    }
    return true;
  }

  // Helper: nearest neighbor in tree (weighted squared L2, tie-break lowest index)
  auto find_nearest = [&](const RrtTree& tree,
                          const std::vector<float>& desired,
                          std::vector<float>& out_starts,
                          std::vector<std::int32_t>& out_parents) {
    const std::int32_t E = P * S_iter;
    out_starts.resize(static_cast<std::size_t>(E) * D);
    out_parents.assign(static_cast<std::size_t>(E), 0);
    for (std::int32_t p = 0; p < P; ++p) {
      const std::int32_t cnt = tree.count[static_cast<std::size_t>(p)];
      const float* tnodes = tree.nodes.data() + static_cast<std::size_t>(p) * N_tree * D;
      for (std::int32_t s = 0; s < S_iter; ++s) {
        const std::int32_t e = p * S_iter + s;
        const float* des = desired.data() + static_cast<std::size_t>(e) * D;
        float best_d2 = std::numeric_limits<float>::infinity();
        std::int32_t best_idx = 0;
        for (std::int32_t n = 0; n < cnt; ++n) {
          const float* nd = tnodes + static_cast<std::size_t>(n) * D;
          float d2 = 0.0f;
          for (std::int32_t j = 0; j < D; ++j) {
            const float diff = (des[j] - nd[j]) * distance_weight_[static_cast<std::size_t>(j)];
            d2 += diff * diff;
          }
          if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = n;
          }
        }
        out_parents[static_cast<std::size_t>(e)] = best_idx;
        std::copy_n(tnodes + static_cast<std::size_t>(best_idx) * D, D,
                    out_starts.data() + static_cast<std::size_t>(e) * D);
      }
    }
  };

  // Helper: steer & batch-evaluate edges (matches kernel_rrt_runtime.py:109-236)
  auto steer_and_eval = [&](const std::vector<float>& starts,
                            const std::vector<float>& desired,
                            std::vector<float>& out_endpoints,
                            std::vector<std::uint8_t>& out_reached,
                            std::vector<std::uint8_t>& out_progressed) -> bool {
    const std::int32_t E = P * S_iter;
    out_endpoints.assign(static_cast<std::size_t>(E) * D, 0.0f);
    out_reached.assign(static_cast<std::size_t>(E), 0u);
    out_progressed.assign(static_cast<std::size_t>(E), 0u);

    std::vector<float> targets(static_cast<std::size_t>(E) * D, 0.0f);
    std::vector<std::int32_t> req_steps(static_cast<std::size_t>(E), 2);
    std::vector<std::int32_t> active_edges;
    active_edges.reserve(static_cast<std::size_t>(E));
    for (std::int32_t p = 0; p < P; ++p) {
      if (active[static_cast<std::size_t>(p)] == 0u) continue;
      for (std::int32_t s = 0; s < S_iter; ++s) {
        active_edges.push_back(p * S_iter + s);
      }
    }
    if (active_edges.empty()) return true;

    // Pack only active edges * fixed_steer_steps for minimal backend work.
    const std::int32_t fixed_steer_steps = config_.fixed_steer_steps;
    const std::int32_t A = static_cast<std::int32_t>(active_edges.size());
    std::vector<float> packed_states(static_cast<std::size_t>(A) * fixed_steer_steps * D, 0.0f);

    for (std::int32_t a = 0; a < A; ++a) {
      const std::int32_t e = active_edges[static_cast<std::size_t>(a)];
      const float* st = starts.data() + static_cast<std::size_t>(e) * D;
      const float* des = desired.data() + static_cast<std::size_t>(e) * D;
      float wmax = 0.0f;
      for (std::int32_t j = 0; j < D; ++j) {
        wmax = std::max(wmax, std::abs(des[j] - st[j]) * distance_weight_[static_cast<std::size_t>(j)]);
      }
      const float scale = std::min(max_extension_distance_ / std::max(wmax, 1.0e-12f), 1.0f);
      float* tgt = targets.data() + static_cast<std::size_t>(e) * D;
      for (std::int32_t j = 0; j < D; ++j) {
        tgt[j] = st[j] + scale * (des[j] - st[j]);
      }
      const float limited = wmax * scale;
      const double raw_rsteps = std::ceil(static_cast<double>(limited) / static_cast<double>(config_.cspace_resolution)) + 1.0;
      const std::int32_t rsteps =
          (!std::isfinite(raw_rsteps) || raw_rsteps >= static_cast<double>(fixed_steer_steps))
              ? fixed_steer_steps
              : std::max<std::int32_t>(2, static_cast<std::int32_t>(raw_rsteps));
      req_steps[static_cast<std::size_t>(e)] = rsteps;
      for (std::int32_t k = 0; k < fixed_steer_steps; ++k) {
        const float alpha = std::min(static_cast<float>(k) / static_cast<float>(rsteps - 1), 1.0f);
        float* dst = packed_states.data() + (static_cast<std::size_t>(a) * fixed_steer_steps + k) * D;
        for (std::int32_t j = 0; j < D; ++j) {
          dst[j] = st[j] + alpha * (tgt[j] - st[j]);
        }
      }
    }

    std::vector<std::uint8_t> feas;
    if (!evaluate_states(packed_states, A * fixed_steer_steps, feas, error_out)) return false;

    const float sim_sq = config_.similarity_threshold * config_.similarity_threshold;
    for (std::int32_t a = 0; a < A; ++a) {
      const std::int32_t e = active_edges[static_cast<std::size_t>(a)];
      const std::int32_t rsteps = req_steps[static_cast<std::size_t>(e)];
      std::int32_t first_bad = fixed_steer_steps;
      for (std::int32_t k = 0; k < rsteps; ++k) {
        if (feas[static_cast<std::size_t>(a) * fixed_steer_steps + k] == 0u) {
          first_bad = k;
          break;
        }
      }
      const std::int32_t ep_idx = (first_bad == fixed_steer_steps) ? (rsteps - 1) : std::max(first_bad - 1, 0);
      const float* ep = packed_states.data() + (static_cast<std::size_t>(a) * fixed_steer_steps + ep_idx) * D;
      std::copy_n(ep, D, out_endpoints.data() + static_cast<std::size_t>(e) * D);

      const float* st = starts.data() + static_cast<std::size_t>(e) * D;
      const float* des = desired.data() + static_cast<std::size_t>(e) * D;
      const float* tgt = targets.data() + static_cast<std::size_t>(e) * D;

      float des_d2 = 0.0f;
      float prog_d2 = 0.0f;
      for (std::int32_t j = 0; j < D; ++j) {
        const float dd = tgt[j] - des[j];
        const float pd = ep[j] - st[j];
        des_d2 += dd * dd;
        prog_d2 += pd * pd;
      }
      out_reached[static_cast<std::size_t>(e)] =
          (first_bad == fixed_steer_steps && des_d2 <= sim_sq) ? 1u : 0u;
      out_progressed[static_cast<std::size_t>(e)] = (prog_d2 > sim_sq) ? 1u : 0u;
    }
    return true;
  };

  // Helper: append valid progressed endpoints to tree
  auto append_tree = [&](RrtTree& tree,
                         const std::vector<float>& endpoints,
                         const std::vector<std::int32_t>& parents,
                         const std::vector<std::uint8_t>& progressed,
                         std::vector<std::int32_t>& out_slots,
                         std::vector<std::uint8_t>& out_written) {
    const std::int32_t E = P * S_iter;
    out_slots.assign(static_cast<std::size_t>(E), -1);
    out_written.assign(static_cast<std::size_t>(E), 0u);
    for (std::int32_t p = 0; p < P; ++p) {
      if (active[static_cast<std::size_t>(p)] == 0u) continue;
      const std::int32_t base = tree.count[static_cast<std::size_t>(p)];
      std::int32_t cur = base;
      for (std::int32_t s = 0; s < S_iter; ++s) {
        const std::int32_t e = p * S_iter + s;
        const std::int32_t par = parents[static_cast<std::size_t>(e)];
        if (progressed[static_cast<std::size_t>(e)] == 0u || par < 0 || par >= base) continue;
        if (cur >= N_tree) break;
        std::copy_n(
            endpoints.data() + static_cast<std::size_t>(e) * D,
            D,
            tree.nodes.data() + (static_cast<std::size_t>(p) * N_tree + cur) * D);
        tree.parent[static_cast<std::size_t>(p) * N_tree + cur] = par;
        out_slots[static_cast<std::size_t>(e)] = cur;
        out_written[static_cast<std::size_t>(e)] = 1u;
        ++cur;
      }
      tree.count[static_cast<std::size_t>(p)] = cur;
    }
  };

  // Stage 3 helper: reconstruct raw paths & run one-shot Visibility-DAG shortcutting
  auto finalize_paths = [&](const std::vector<std::int32_t>& conn_start,
                            const std::vector<std::int32_t>& conn_goal,
                            std::int32_t iter_count,
                            bool& any_succeeded) -> bool {
    any_succeeded = false;
    std::vector<std::vector<float>> raw_paths(static_cast<std::size_t>(P));
    std::vector<std::int32_t> raw_counts(static_cast<std::size_t>(P), 0);

    for (std::int32_t p = 0; p < P; ++p) {
      const std::int32_t s_idx = conn_start[static_cast<std::size_t>(p)];
      const std::int32_t g_idx = conn_goal[static_cast<std::size_t>(p)];
      if (s_idx < 0 || g_idx < 0) continue;

      std::vector<std::int32_t> s_chain;
      std::vector<std::int32_t> g_chain;
      bool bad = false;
      std::int32_t cur = s_idx;
      while (cur >= 0) {
        if (static_cast<std::int32_t>(s_chain.size()) >= N_path ||
            cur >= start_tree.count[static_cast<std::size_t>(p)]) {
          bad = true;
          break;
        }
        s_chain.push_back(cur);
        cur = start_tree.parent[static_cast<std::size_t>(p) * N_tree + cur];
      }
      cur = g_idx;
      while (!bad && cur >= 0) {
        if (static_cast<std::int32_t>(g_chain.size()) >= N_path ||
            cur >= goal_tree.count[static_cast<std::size_t>(p)]) {
          bad = true;
          break;
        }
        g_chain.push_back(cur);
        cur = goal_tree.parent[static_cast<std::size_t>(p) * N_tree + cur];
      }
      if (bad || s_chain.empty() || g_chain.empty()) continue;

      const float* sn = start_tree.nodes.data() + (static_cast<std::size_t>(p) * N_tree + s_idx) * D;
      const float* gn = goal_tree.nodes.data() + (static_cast<std::size_t>(p) * N_tree + g_idx) * D;
      float dup_d2 = 0.0f;
      for (std::int32_t j = 0; j < D; ++j) {
        const float d = sn[j] - gn[j];
        dup_d2 += d * d;
      }
      const std::size_t goal_skip = (dup_d2 <= 1.0e-14f) ? 1u : 0u;
      const std::int32_t total =
          static_cast<std::int32_t>(s_chain.size() + g_chain.size() - goal_skip);
      if (total < 2 || total > N_path) continue;

      raw_paths[static_cast<std::size_t>(p)].resize(static_cast<std::size_t>(total) * D);
      std::int32_t out_k = 0;
      for (std::int32_t k = static_cast<std::int32_t>(s_chain.size()) - 1; k >= 0; --k) {
        const float* nd = start_tree.nodes.data() +
                          (static_cast<std::size_t>(p) * N_tree + s_chain[static_cast<std::size_t>(k)]) * D;
        std::copy_n(nd, D, raw_paths[static_cast<std::size_t>(p)].data() + static_cast<std::size_t>(out_k++) * D);
      }
      for (std::size_t k = goal_skip; k < g_chain.size(); ++k) {
        const float* nd = goal_tree.nodes.data() +
                          (static_cast<std::size_t>(p) * N_tree + g_chain[k]) * D;
        std::copy_n(nd, D, raw_paths[static_cast<std::size_t>(p)].data() + static_cast<std::size_t>(out_k++) * D);
      }
      raw_counts[static_cast<std::size_t>(p)] = total;
    }

    // Build pair table ordered by descending gap, ascending source (rrt_path_shortcut.py:78-88)
    struct Pair {
      std::int32_t src;
      std::int32_t dst;
    };
    const std::int32_t shortcut_cap = config_.shortcut_path_capacity;
    const std::int32_t shortcut_state_cap = config_.shortcut_state_capacity;
    std::vector<Pair> pair_table;
    for (std::int32_t gap = shortcut_cap - 1; gap >= 2; --gap) {
      for (std::int32_t s = 0; s <= shortcut_cap - gap - 1; ++s) {
        pair_table.push_back({s, s + gap});
      }
    }

    struct PackedEdge {
      std::int32_t plan_idx;
      std::int32_t src;
      std::int32_t dst;
      std::int32_t offset;
      std::int32_t steps;
    };
    std::vector<PackedEdge> packed_edges;
    std::vector<float> shortcut_states;

    for (std::int32_t p = 0; p < P; ++p) {
      const std::int32_t n = raw_counts[static_cast<std::size_t>(p)];
      if (n < 2 || n > shortcut_cap) continue;
      std::int32_t used_states = 0;
      const auto& rp = raw_paths[static_cast<std::size_t>(p)];
      for (const auto& pr : pair_table) {
        if (pr.dst >= n) continue;
        const float* a = rp.data() + static_cast<std::size_t>(pr.src) * D;
        const float* b = rp.data() + static_cast<std::size_t>(pr.dst) * D;
        float wmax = 0.0f;
        for (std::int32_t j = 0; j < D; ++j) {
          wmax = std::max(wmax, std::abs(b[j] - a[j]) * distance_weight_[static_cast<std::size_t>(j)]);
        }
        const double raw_steps =
            std::ceil(static_cast<double>(wmax) / static_cast<double>(config_.cspace_resolution)) - 1.0;
        if (!std::isfinite(raw_steps) || raw_steps > static_cast<double>(shortcut_state_cap - used_states)) {
          continue;
        }
        const std::int32_t steps = std::max<std::int32_t>(0, static_cast<std::int32_t>(raw_steps));
        const std::int32_t off = static_cast<std::int32_t>(shortcut_states.size() / static_cast<std::size_t>(D));
        for (std::int32_t k = 0; k < steps; ++k) {
          const float alpha = static_cast<float>(k + 1) / static_cast<float>(steps + 1);
          for (std::int32_t j = 0; j < D; ++j) {
            shortcut_states.push_back(a[j] + alpha * (b[j] - a[j]));
          }
        }
        packed_edges.push_back({p, pr.src, pr.dst, off, steps});
        used_states += steps;
      }
    }

    std::vector<std::uint8_t> sc_feas;
    const std::int32_t total_sc_states =
        static_cast<std::int32_t>(shortcut_states.size() / static_cast<std::size_t>(D));
    if (total_sc_states > 0) {
      if (!evaluate_states(shortcut_states, total_sc_states, sc_feas, error_out)) return false;
    }

    // Visibility table per plan and DAG DP
    for (std::int32_t p = 0; p < P; ++p) {
      req.iterations[p] = iter_count;
      const std::int32_t n = raw_counts[static_cast<std::size_t>(p)];
      if (n < 2) continue;
      float* out_p = req.path + static_cast<std::size_t>(p) * N_path * D;
      const auto& rp = raw_paths[static_cast<std::size_t>(p)];

      if (n > shortcut_cap) {
        std::copy_n(rp.data(), static_cast<std::size_t>(n) * D, out_p);
        req.path_count[p] = n;
        req.success[p] = 1u;
        req.iterations[p] = iter_count;
        any_succeeded = true;
        continue;
      }

      std::vector<std::uint8_t> vis(static_cast<std::size_t>(n * n), 0u);
      for (std::int32_t i = 0; i + 1 < n; ++i) vis[static_cast<std::size_t>(i * n + (i + 1))] = 1u;
      for (const auto& pe : packed_edges) {
        if (pe.plan_idx != p) continue;
        bool ok = true;
        for (std::int32_t k = 0; k < pe.steps; ++k) {
          if (sc_feas[static_cast<std::size_t>(pe.offset + k)] == 0u) {
            ok = false;
            break;
          }
        }
        if (ok) vis[static_cast<std::size_t>(pe.src * n + pe.dst)] = 1u;
      }

      auto edge_len = [&](std::int32_t u, std::int32_t v) -> float {
        const float* a = rp.data() + static_cast<std::size_t>(u) * D;
        const float* b = rp.data() + static_cast<std::size_t>(v) * D;
        float s2 = 0.0f;
        for (std::int32_t j = 0; j < D; ++j) {
          const float d = (b[j] - a[j]) * distance_weight_[static_cast<std::size_t>(j)];
          s2 += d * d;
        }
        return std::sqrt(s2);
      };

      // Lexicographical DP: minimize (hops, weighted_L2_cost, source)
      std::vector<std::int32_t> dp_hops(static_cast<std::size_t>(n), std::numeric_limits<std::int32_t>::max());
      std::vector<float> dp_cost(static_cast<std::size_t>(n), std::numeric_limits<float>::infinity());
      std::vector<std::int32_t> dp_prev(static_cast<std::size_t>(n), -1);
      dp_hops[0] = 0;
      dp_cost[0] = 0.0f;

      for (std::int32_t dst = 1; dst < n; ++dst) {
        for (std::int32_t src = 0; src < dst; ++src) {
          if (vis[static_cast<std::size_t>(src * n + dst)] == 0u) continue;
          if (dp_hops[static_cast<std::size_t>(src)] == std::numeric_limits<std::int32_t>::max()) continue;
          const std::int32_t cand_hops = dp_hops[static_cast<std::size_t>(src)] + 1;
          const float cand_cost = dp_cost[static_cast<std::size_t>(src)] + edge_len(src, dst);
          const bool better =
              (cand_hops < dp_hops[static_cast<std::size_t>(dst)]) ||
              (cand_hops == dp_hops[static_cast<std::size_t>(dst)] &&
               cand_cost < dp_cost[static_cast<std::size_t>(dst)]);
          if (better) {
            dp_hops[static_cast<std::size_t>(dst)] = cand_hops;
            dp_cost[static_cast<std::size_t>(dst)] = cand_cost;
            dp_prev[static_cast<std::size_t>(dst)] = src;
          }
        }
      }

      std::vector<std::int32_t> sel;
      std::int32_t cur = n - 1;
      while (cur >= 0) {
        sel.push_back(cur);
        cur = dp_prev[static_cast<std::size_t>(cur)];
      }
      std::reverse(sel.begin(), sel.end());
      if (sel.size() >= 2u && sel.front() == 0) {
        for (std::size_t k = 0; k < sel.size(); ++k) {
          std::copy_n(
              rp.data() + static_cast<std::size_t>(sel[k]) * D,
              D,
              out_p + k * static_cast<std::size_t>(D));
        }
        req.path_count[p] = static_cast<std::int32_t>(sel.size());
        req.success[p] = 1u;
        req.iterations[p] = iter_count;
        any_succeeded = true;
      }
    }
    return true;
  };

  // --- Stage 2: Alternating Bidirectional Growth Loop ---
  std::vector<std::int32_t> conn_start(static_cast<std::size_t>(P), -1);
  std::vector<std::int32_t> conn_goal(static_cast<std::size_t>(P), -1);

  std::vector<float> desired(static_cast<std::size_t>(P) * S_iter * D, 0.0f);
  std::vector<float> active_starts, active_endpoints;
  std::vector<std::int32_t> active_parents, active_slots;
  std::vector<std::uint8_t> active_reached, active_progressed, active_written;

  std::vector<float> passive_starts, passive_endpoints;
  std::vector<std::int32_t> passive_parents, passive_slots;
  std::vector<std::uint8_t> passive_reached, passive_progressed, passive_written;

  for (std::int32_t iter = 0; iter < config_.max_iterations; ++iter) {
    const bool start_is_active = (iter % 2 == 0);
    RrtTree& active_tree = start_is_active ? start_tree : goal_tree;
    RrtTree& passive_tree = start_is_active ? goal_tree : start_tree;

    // Fetch next Halton sample slice using upstream dual-cursor ring buffer
    const std::int32_t rows = P * S_iter;
    std::int32_t* cursor = (rows <= sample_buffer_size_ / 2) ? &sample_cursor_ : &large_sample_cursor_;
    const std::int32_t cycle = (rows <= sample_buffer_size_ / 2) ? sample_buffer_size_ : storage_rows_;
    if (rows > cycle) {
      error_out = "RrtPlanner::plan: sample request exceeds Halton storage capacity";
      return false;
    }
    if (*cursor + rows > cycle) *cursor = 0;
    std::copy_n(
        halton_samples_.data() + static_cast<std::size_t>(*cursor) * D,
        static_cast<std::size_t>(rows) * D,
        desired.data());
    *cursor += rows;

    // Extend active tree toward samples
    find_nearest(active_tree, desired, active_starts, active_parents);
    if (!steer_and_eval(active_starts, desired, active_endpoints, active_reached, active_progressed)) {
      return false;
    }
    append_tree(active_tree, active_endpoints, active_parents, active_progressed, active_slots, active_written);

    // Connect passive tree toward active endpoints
    find_nearest(passive_tree, active_endpoints, passive_starts, passive_parents);
    if (!steer_and_eval(passive_starts, active_endpoints, passive_endpoints, passive_reached, passive_progressed)) {
      return false;
    }
    append_tree(passive_tree, passive_endpoints, passive_parents, passive_progressed, passive_slots, passive_written);

    // Select first connection per active plan
    bool any_connected = false;
    for (std::int32_t p = 0; p < P; ++p) {
      if (active[static_cast<std::size_t>(p)] == 0u) continue;
      for (std::int32_t s = 0; s < S_iter; ++s) {
        const std::int32_t c = p * S_iter + s;
        if (passive_reached[static_cast<std::size_t>(c)] != 0u &&
            active_written[static_cast<std::size_t>(c)] != 0u) {
          const std::int32_t a_idx = active_slots[static_cast<std::size_t>(c)];
          const std::int32_t p_idx = (passive_written[static_cast<std::size_t>(c)] != 0u)
                                         ? passive_slots[static_cast<std::size_t>(c)]
                                         : passive_parents[static_cast<std::size_t>(c)];
          conn_start[static_cast<std::size_t>(p)] = start_is_active ? a_idx : p_idx;
          conn_goal[static_cast<std::size_t>(p)] = start_is_active ? p_idx : a_idx;
          active[static_cast<std::size_t>(p)] = 0u;
          any_connected = true;
          break;
        }
      }
    }

    if (any_connected) {
      bool any_succeeded = false;
      if (!finalize_paths(conn_start, conn_goal, iter + 1, any_succeeded)) return false;
      if (any_succeeded) return true;
    }
  }

  for (std::int32_t p = 0; p < P; ++p) {
    if (req.success[p] == 0u) req.iterations[p] = config_.max_iterations;
  }
  return true;
}

}  // namespace vkrobo
