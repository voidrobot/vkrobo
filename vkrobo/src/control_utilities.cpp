#include "vkrobo/control_utilities.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace vkrobo {

namespace {

constexpr float kPi = 3.14159265358979323846f;

void ensure_state_vectors(FilteredJointState& state, size_t dof) {
  if (state.position.size() != dof) {
    state.position.assign(dof, 0.0f);
  }
  if (state.velocity.size() != dof) {
    state.velocity.assign(dof, 0.0f);
  }
  if (state.acceleration.size() != dof) {
    state.acceleration.assign(dof, 0.0f);
  }
  if (state.jerk.size() != dof) {
    state.jerk.assign(dof, 0.0f);
  }
}

float sign_nonzero(float v) {
  if (v > 0.0f) return 1.0f;
  if (v < 0.0f) return -1.0f;
  return 0.0f;
}

void query_mesh_sdf_batch(const MeshBvh& mesh,
                          ComputeBackend* backend,
                          const std::vector<float>& pts_xyz,
                          std::vector<float>& sdf_out,
                          std::vector<float>& grad_xyz_out) {
  const size_t n = pts_xyz.size() / 3;
  sdf_out.resize(n);
  grad_xyz_out.resize(n * 3);
  if (n == 0) {
    return;
  }
  if (backend != nullptr) {
    MeshSdfBatchOutput batch_out;
    std::string err;
    if (!backend->compute_mesh_sdf(mesh, pts_xyz, 1e6f, batch_out, err)) {
      throw std::runtime_error("morphit_sphere_fit: compute_mesh_sdf failed: " + err);
    }
    sdf_out = std::move(batch_out.signed_distances);
    grad_xyz_out = std::move(batch_out.grad_outward);
    return;
  }
  for (size_t i = 0; i < n; ++i) {
    const std::array<float, 3> p = {pts_xyz[3 * i], pts_xyz[3 * i + 1], pts_xyz[3 * i + 2]};
    const MeshSdfQueryResult r = mesh.query_point_sdf(p, 1e6f);
    sdf_out[i] = r.signed_distance;
    grad_xyz_out[3 * i] = r.grad_outward[0];
    grad_xyz_out[3 * i + 1] = r.grad_outward[1];
    grad_xyz_out[3 * i + 2] = r.grad_outward[2];
  }
}

struct AdamState {
  std::vector<std::array<float, 3>> m_c;
  std::vector<std::array<float, 3>> v_c;
  std::vector<float> m_r;
  std::vector<float> v_r;
  uint32_t step = 0;

  void reset(size_t n) {
    m_c.assign(n, {0.0f, 0.0f, 0.0f});
    v_c.assign(n, {0.0f, 0.0f, 0.0f});
    m_r.assign(n, 0.0f);
    v_r.assign(n, 0.0f);
    step = 0;
  }
};

void clip_grad_norm_vec3(std::vector<std::array<float, 3>>& g, float max_norm) {
  if (max_norm <= 0.0f) return;
  double sum_sq = 0.0;
  for (const auto& v : g) {
    sum_sq += static_cast<double>(v[0]) * v[0] +
              static_cast<double>(v[1]) * v[1] +
              static_cast<double>(v[2]) * v[2];
  }
  const double norm = std::sqrt(sum_sq);
  if (norm > static_cast<double>(max_norm) && norm > 1e-12) {
    const float scale = static_cast<float>(static_cast<double>(max_norm) / norm);
    for (auto& v : g) {
      v[0] *= scale;
      v[1] *= scale;
      v[2] *= scale;
    }
  }
}

void clip_grad_norm_scalar(std::vector<float>& g, float max_norm) {
  if (max_norm <= 0.0f) return;
  double sum_sq = 0.0;
  for (float v : g) {
    sum_sq += static_cast<double>(v) * v;
  }
  const double norm = std::sqrt(sum_sq);
  if (norm > static_cast<double>(max_norm) && norm > 1e-12) {
    const float scale = static_cast<float>(static_cast<double>(max_norm) / norm);
    for (float& v : g) {
      v *= scale;
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. JointStateFilter
// ---------------------------------------------------------------------------

JointStateFilter::JointStateFilter(const JointFilterConfig& cfg) : cfg_(cfg) {}

void JointStateFilter::assign_state(const FilteredJointState& state) {
  cmd_state_ = state;
  ensure_state_vectors(cmd_state_, cmd_state_.position.size());
  has_state_ = true;
}

FilteredJointState JointStateFilter::filter_joint_state(const FilteredJointState& raw_state) {
  if (!cfg_.enable) {
    return raw_state;
  }
  FilteredJointState raw = raw_state;
  ensure_state_vectors(raw, raw.position.size());

  if (!has_state_ || cmd_state_.position.size() != raw.position.size()) {
    assign_state(raw);
    return cmd_state_;
  }

  const size_t dof = raw.position.size();
  const float cp = cfg_.coeff.position;
  const float cv = cfg_.coeff.velocity;
  const float ca = cfg_.coeff.acceleration;
  const float cj = cfg_.coeff.jerk;
  for (size_t i = 0; i < dof; ++i) {
    cmd_state_.position[i] = cp * raw.position[i] + (1.0f - cp) * cmd_state_.position[i];
    cmd_state_.velocity[i] = cv * raw.velocity[i] + (1.0f - cv) * cmd_state_.velocity[i];
    cmd_state_.acceleration[i] =
        ca * raw.acceleration[i] + (1.0f - ca) * cmd_state_.acceleration[i];
    cmd_state_.jerk[i] = cj * raw.jerk[i] + (1.0f - cj) * cmd_state_.jerk[i];
  }
  return cmd_state_;
}

FilteredJointState JointStateFilter::integrate_action(
    const std::vector<float>& action,
    const FilteredJointState* override_state,
    float dt_override) {
  switch (cfg_.control_space) {
    case ControlSpaceMode::kAcceleration:
      return integrate_acc(action, override_state, dt_override);
    case ControlSpaceMode::kVelocity:
      return integrate_vel(action, override_state, dt_override);
    case ControlSpaceMode::kPosition:
      return integrate_pos(action, override_state, dt_override);
    case ControlSpaceMode::kJerk:
      return integrate_jerk(action, override_state, dt_override);
  }
  return integrate_acc(action, override_state, dt_override);
}

FilteredJointState JointStateFilter::integrate_jerk(
    const std::vector<float>& qddd_des,
    const FilteredJointState* override_state,
    float dt_override) {
  const float dt = (dt_override > 0.0f) ? dt_override : cfg_.dt;
  if (override_state != nullptr) {
    assign_state(*override_state);
  }
  if (!has_state_) {
    throw std::runtime_error("JointStateFilter::integrate_jerk called before state initialization");
  }
  const size_t dof = cmd_state_.position.size();
  if (qddd_des.size() != dof) {
    throw std::invalid_argument("JointStateFilter::integrate_jerk dimension mismatch");
  }
  for (size_t i = 0; i < dof; ++i) {
    cmd_state_.jerk[i] = qddd_des[i];
    cmd_state_.acceleration[i] += qddd_des[i] * dt;
    cmd_state_.velocity[i] += cmd_state_.acceleration[i] * dt;
    cmd_state_.position[i] += cmd_state_.velocity[i] * dt;
  }
  return cmd_state_;
}

FilteredJointState JointStateFilter::integrate_acc(
    const std::vector<float>& qdd_des,
    const FilteredJointState* override_state,
    float dt_override) {
  const float dt = (dt_override > 0.0f) ? dt_override : cfg_.dt;
  if (override_state != nullptr) {
    assign_state(*override_state);
  }
  if (!has_state_) {
    throw std::runtime_error("JointStateFilter::integrate_acc called before state initialization");
  }
  const size_t dof = cmd_state_.position.size();
  if (qdd_des.size() != dof) {
    throw std::invalid_argument("JointStateFilter::integrate_acc dimension mismatch");
  }
  for (size_t i = 0; i < dof; ++i) {
    cmd_state_.acceleration[i] = qdd_des[i];
    cmd_state_.velocity[i] += qdd_des[i] * dt;
    cmd_state_.position[i] += cmd_state_.velocity[i] * dt;
    cmd_state_.jerk[i] = 0.0f;
  }
  return cmd_state_;
}

FilteredJointState JointStateFilter::integrate_vel(
    const std::vector<float>& qd_des,
    const FilteredJointState* override_state,
    float dt_override) {
  const float dt = (dt_override > 0.0f) ? dt_override : cfg_.dt;
  if (override_state != nullptr) {
    assign_state(*override_state);
  }
  if (!has_state_) {
    throw std::runtime_error("JointStateFilter::integrate_vel called before state initialization");
  }
  const size_t dof = cmd_state_.position.size();
  if (qd_des.size() != dof) {
    throw std::invalid_argument("JointStateFilter::integrate_vel dimension mismatch");
  }
  for (size_t i = 0; i < dof; ++i) {
    cmd_state_.velocity[i] = qd_des[i];
    cmd_state_.position[i] += cmd_state_.velocity[i] * dt;
  }
  return cmd_state_;
}

FilteredJointState JointStateFilter::integrate_pos(
    const std::vector<float>& q_des,
    const FilteredJointState* override_state,
    float dt_override) {
  const float dt = (dt_override > 0.0f) ? dt_override : cfg_.dt;
  if (override_state != nullptr) {
    assign_state(*override_state);
  }
  if (!has_state_) {
    throw std::runtime_error("JointStateFilter::integrate_pos called before state initialization");
  }
  const size_t dof = cmd_state_.position.size();
  if (q_des.size() != dof) {
    throw std::invalid_argument("JointStateFilter::integrate_pos dimension mismatch");
  }
  for (size_t i = 0; i < dof; ++i) {
    if (!cfg_.teleport_mode && dt > 0.0f) {
      cmd_state_.velocity[i] = (q_des[i] - cmd_state_.position[i]) / dt;
    }
    cmd_state_.position[i] = q_des[i];
  }
  return cmd_state_;
}

void JointStateFilter::reset() {
  has_state_ = false;
  cmd_state_ = {};
}

// ---------------------------------------------------------------------------
// 2. TrajectoryExecutionManager
// ---------------------------------------------------------------------------

TrajectoryExecutionManager::TrajectoryExecutionManager(
    uint32_t interpolation_steps,
    uint32_t command_start_idx,
    uint32_t command_end_idx)
    : interpolation_steps_(std::max<uint32_t>(1, interpolation_steps)),
      command_start_idx_(command_start_idx),
      command_end_idx_(command_end_idx > 0 ? command_end_idx : interpolation_steps_ * 2) {}

void TrajectoryExecutionManager::update_state_action_buffers(
    uint32_t dof,
    uint32_t state_horizon,
    const std::vector<float>& state_positions,
    uint32_t action_horizon,
    const std::vector<float>& action_trajectory,
    const std::vector<float>& state_velocities,
    const std::vector<float>& state_accelerations) {
  if (dof == 0 || state_horizon == 0 || action_horizon == 0) {
    throw std::invalid_argument("TrajectoryExecutionManager: zero dimension buffer");
  }
  if (state_positions.size() != static_cast<size_t>(state_horizon) * dof ||
      action_trajectory.size() != static_cast<size_t>(action_horizon) * dof) {
    throw std::invalid_argument("TrajectoryExecutionManager: buffer size mismatch");
  }
  dof_ = dof;
  state_horizon_ = state_horizon;
  action_horizon_ = action_horizon;
  state_positions_ = state_positions;
  state_velocities_ = state_velocities.size() == state_positions.size()
                          ? state_velocities
                          : std::vector<float>(state_positions.size(), 0.0f);
  state_accelerations_ = state_accelerations.size() == state_positions.size()
                             ? state_accelerations
                             : std::vector<float>(state_positions.size(), 0.0f);
  action_trajectory_ = action_trajectory;
  current_command_idx_ = 0;
}

bool TrajectoryExecutionManager::has_valid_action_buffer() const {
  return !action_trajectory_.empty() && dof_ > 0 && action_horizon_ > 0;
}

bool TrajectoryExecutionManager::has_valid_next_command() const {
  if (!has_valid_action_buffer()) {
    return false;
  }
  if (current_command_idx_ >= interpolation_steps_) {
    return false;
  }
  return (command_start_idx_ + current_command_idx_) < state_horizon_;
}

FilteredJointState TrajectoryExecutionManager::get_next_command() {
  if (!has_valid_action_buffer()) {
    throw std::runtime_error("TrajectoryExecutionManager: no valid action buffer");
  }
  const uint32_t idx = command_start_idx_ + current_command_idx_;
  if (idx >= state_horizon_) {
    throw std::out_of_range("TrajectoryExecutionManager: horizon index out of range");
  }
  FilteredJointState out;
  out.position.resize(dof_);
  out.velocity.resize(dof_);
  out.acceleration.resize(dof_);
  out.jerk.assign(dof_, 0.0f);
  const size_t base = static_cast<size_t>(idx) * dof_;
  for (uint32_t j = 0; j < dof_; ++j) {
    out.position[j] = state_positions_[base + j];
    out.velocity[j] = state_velocities_[base + j];
    out.acceleration[j] = state_accelerations_[base + j];
  }
  ++current_command_idx_;
  return out;
}

std::vector<float> TrajectoryExecutionManager::get_command_sequence() const {
  if (!has_valid_action_buffer()) {
    throw std::runtime_error("TrajectoryExecutionManager: no valid action buffer");
  }
  const uint32_t start = std::min(command_start_idx_, state_horizon_);
  const uint32_t end = std::min(command_end_idx_, state_horizon_);
  if (end <= start) {
    return {};
  }
  const size_t offset = static_cast<size_t>(start) * dof_;
  const size_t count = static_cast<size_t>(end - start) * dof_;
  return std::vector<float>(state_positions_.begin() + offset,
                            state_positions_.begin() + offset + count);
}

std::vector<float> TrajectoryExecutionManager::get_shifted_action_buffer() const {
  if (!has_valid_action_buffer()) {
    throw std::runtime_error("TrajectoryExecutionManager: no valid action buffer");
  }
  const uint32_t shift = current_command_idx_ / interpolation_steps_;
  if (shift >= action_horizon_) {
    throw std::out_of_range("TrajectoryExecutionManager: shifted action index out of bounds");
  }
  std::vector<float> shifted(action_trajectory_.size(), 0.0f);
  if (action_horizon_ == 1 || shift == 0) {
    return action_trajectory_;
  }
  for (uint32_t t = 0; t < action_horizon_; ++t) {
    const uint32_t src_t = std::min(t + shift, action_horizon_ - 1);
    const size_t dst_base = static_cast<size_t>(t) * dof_;
    const size_t src_base = static_cast<size_t>(src_t) * dof_;
    for (uint32_t j = 0; j < dof_; ++j) {
      shifted[dst_base + j] = action_trajectory_[src_base + j];
    }
  }
  return shifted;
}

// ---------------------------------------------------------------------------
// 3. prepare_safe_deceleration_trajectory
// ---------------------------------------------------------------------------

SafeDecelerationResult prepare_safe_deceleration_trajectory(
    const FilteredJointState& current_state,
    const SafeDecelerationConfig& cfg) {
  const size_t dof = current_state.position.size();
  const uint32_t H = std::max<uint32_t>(1, cfg.action_horizon);
  SafeDecelerationResult res;
  res.positions.assign(static_cast<size_t>(H) * dof, 0.0f);
  res.velocities.assign(static_cast<size_t>(H) * dof, 0.0f);
  res.accelerations.assign(static_cast<size_t>(H) * dof, 0.0f);

  if (dof == 0) {
    return res;
  }

  std::vector<float> vel(dof, 0.0f);
  if (current_state.velocity.size() == dof) {
    vel = current_state.velocity;
  }
  std::vector<float> acc(dof, 0.0f);
  if (current_state.acceleration.size() == dof) {
    acc = current_state.acceleration;
  }

  bool any_moving = false;
  for (size_t j = 0; j < dof; ++j) {
    if (std::fabs(vel[j]) > 1e-6f) {
      any_moving = true;
      break;
    }
  }

  if (!cfg.use_deceleration_on_failure || !any_moving) {
    res.used_deceleration = false;
    for (uint32_t t = 0; t < H; ++t) {
      const size_t base = static_cast<size_t>(t) * dof;
      for (size_t j = 0; j < dof; ++j) {
        res.positions[base + j] = current_state.position[j];
      }
    }
    return res;
  }

  res.used_deceleration = true;
  const float max_decel = std::max(cfg.max_deceleration, 1e-3f);
  const uint32_t transition_steps = std::min<uint32_t>(5, H / 3);
  const float dt = std::max(cfg.dt, 1e-5f);

  // Step 1: Build acceleration profile [H, dof] opposing initial velocity.
  for (uint32_t t = 0; t < H; ++t) {
    const float s = (H > 1) ? (static_cast<float>(t) / static_cast<float>(H - 1)) : 0.0f;
    float target_mag = 0.0f;
    switch (cfg.profile) {
      case DecelerationProfile::kLinear:
        target_mag = max_decel * (1.0f - s);
        break;
      case DecelerationProfile::kSmooth:
        target_mag = max_decel * (std::cos(s * kPi) + 1.0f) * 0.5f;
        break;
      case DecelerationProfile::kExponential:
      default:
        target_mag = max_decel * std::exp(-3.0f * s);
        break;
    }

    const size_t base = static_cast<size_t>(t) * dof;
    for (size_t j = 0; j < dof; ++j) {
      if (std::fabs(vel[j]) <= 1e-6f) {
        res.accelerations[base + j] = 0.0f;
        continue;
      }
      const float desired_dir = -sign_nonzero(vel[j]);
      float a_val = desired_dir * target_mag;
      if (t < transition_steps) {
        const float denom = static_cast<float>(std::max<uint32_t>(transition_steps - 1, 1));
        const float blend = static_cast<float>(t) / denom;
        const float blended = (1.0f - blend) * acc[j] + blend * a_val;
        const float mag = std::clamp(std::fabs(blended), 0.0f, max_decel);
        a_val = sign_nonzero(blended) * mag;
      }
      res.accelerations[base + j] = a_val;
    }
  }

  // Step 2: Double integration with zero-crossing clamp.
  for (size_t j = 0; j < dof; ++j) {
    res.positions[j] = current_state.position[j];
    res.velocities[j] = vel[j];
  }
  for (uint32_t t = 1; t < H; ++t) {
    const size_t prev_base = static_cast<size_t>(t - 1) * dof;
    const size_t cur_base = static_cast<size_t>(t) * dof;
    for (size_t j = 0; j < dof; ++j) {
      const float prev_v = res.velocities[prev_base + j];
      const float prev_p = res.positions[prev_base + j];
      float new_v = prev_v + res.accelerations[prev_base + j] * dt;

      const float init_sign = sign_nonzero(vel[j]);
      const float cur_sign = sign_nonzero(new_v);
      const bool dir_changed = (init_sign != cur_sign) && (std::fabs(vel[j]) > 1e-6f);
      if (dir_changed || std::fabs(new_v) < 1e-6f) {
        new_v = 0.0f;
      }
      res.velocities[cur_base + j] = new_v;
      res.positions[cur_base + j] = prev_p + prev_v * dt;
    }
  }

  return res;
}

// ---------------------------------------------------------------------------
// 4. MorphIt Sphere Fitting
// ---------------------------------------------------------------------------

MorphItResult morphit_sphere_fit(
    const MeshBvh& mesh,
    const MorphItConfig& cfg,
    ComputeBackend* backend,
    const std::vector<std::array<float, 3>>& init_centers,
    const std::vector<float>& init_radii) {
  MorphItResult result;
  if (mesh.triangle_count() == 0) {
    return result;
  }

  const std::array<float, 3> bmin = mesh.bounds_min();
  const std::array<float, 3> bmax = mesh.bounds_max();
  const float dx = bmax[0] - bmin[0];
  const float dy = bmax[1] - bmin[1];
  const float dz = bmax[2] - bmin[2];
  const float mesh_extent = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (mesh_extent < 1e-8f) {
    return result;
  }
  if (!std::isfinite(cfg.temperature_ratio) || cfg.temperature_ratio <= 0.0f) {
    throw std::invalid_argument("morphit_sphere_fit: temperature_ratio must be finite > 0");
  }
  const float mesh_extent_sq = mesh_extent * mesh_extent;
  const float temperature = mesh_extent * cfg.temperature_ratio;
  const float radius_threshold = cfg.radius_threshold_ratio * mesh_extent;
  const float coverage_threshold = cfg.coverage_threshold_ratio * mesh_extent;
  const uint32_t max_spheres =
      (cfg.max_spheres == 0) ? std::max<uint32_t>(cfg.num_spheres, 300) : cfg.max_spheres;

  std::mt19937 rng(cfg.seed);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  // 1. Sample interior points (uniform AABB rejection with SDF < 0).
  const uint32_t target_inside = std::max<uint32_t>(16, cfg.num_inside_samples);
  std::vector<std::array<float, 3>> inside_samples;
  inside_samples.reserve(target_inside);

  const uint32_t batch_cand = target_inside * 4;
  std::vector<float> cand_xyz(static_cast<size_t>(batch_cand) * 3);
  const uint32_t max_attempts = std::max<uint32_t>(1, cfg.interior_sample_max_attempts);
  for (uint32_t attempt = 0; attempt < max_attempts && inside_samples.size() < target_inside; ++attempt) {
    for (uint32_t i = 0; i < batch_cand; ++i) {
      cand_xyz[3 * i + 0] = bmin[0] + u01(rng) * dx;
      cand_xyz[3 * i + 1] = bmin[1] + u01(rng) * dy;
      cand_xyz[3 * i + 2] = bmin[2] + u01(rng) * dz;
    }
    std::vector<float> cand_sdf;
    std::vector<float> cand_grad;
    query_mesh_sdf_batch(mesh, backend, cand_xyz, cand_sdf, cand_grad);
    for (uint32_t i = 0; i < batch_cand && inside_samples.size() < target_inside; ++i) {
      if (cand_sdf[i] < 0.0f) {
        inside_samples.push_back({cand_xyz[3 * i], cand_xyz[3 * i + 1], cand_xyz[3 * i + 2]});
      }
    }
  }

  if (inside_samples.empty()) {
    return result;
  }

  // 2. Initialize spheres (either caller-provided or farthest-point seeding).
  std::vector<std::array<float, 3>> centers = init_centers;
  std::vector<float> radii = init_radii;
  if (centers.empty() || centers.size() != radii.size()) {
    const uint32_t n_init =
        std::min<uint32_t>(std::max<uint32_t>(1, cfg.num_spheres),
                           static_cast<uint32_t>(inside_samples.size()));
    centers.clear();
    centers.reserve(n_init);
    std::vector<float> min_d2(inside_samples.size(), std::numeric_limits<float>::max());
    size_t pick = 0;
    for (uint32_t k = 0; k < n_init; ++k) {
      centers.push_back(inside_samples[pick]);
      size_t next_pick = 0;
      float best_d2 = -1.0f;
      for (size_t i = 0; i < inside_samples.size(); ++i) {
        const float ex = inside_samples[i][0] - centers.back()[0];
        const float ey = inside_samples[i][1] - centers.back()[1];
        const float ez = inside_samples[i][2] - centers.back()[2];
        const float d2 = ex * ex + ey * ey + ez * ez;
        if (d2 < min_d2[i]) min_d2[i] = d2;
        if (min_d2[i] > best_d2) {
          best_d2 = min_d2[i];
          next_pick = i;
        }
      }
      pick = next_pick;
    }
    std::vector<float> init_xyz(centers.size() * 3);
    for (size_t i = 0; i < centers.size(); ++i) {
      init_xyz[3 * i + 0] = centers[i][0];
      init_xyz[3 * i + 1] = centers[i][1];
      init_xyz[3 * i + 2] = centers[i][2];
    }
    std::vector<float> init_sdf, init_grad;
    query_mesh_sdf_batch(mesh, backend, init_xyz, init_sdf, init_grad);
    radii.resize(centers.size());
    for (size_t i = 0; i < centers.size(); ++i) {
      radii[i] = std::max(std::fabs(init_sdf[i]), 1e-4f);
    }
  }

  // 3. Precompute unit-sphere directions for protrusion loss.
  const uint32_t K = std::max<uint32_t>(8, cfg.loss_weights.protrusion_samples);
  std::vector<std::array<float, 3>> prot_dirs(K);
  for (uint32_t k = 0; k < K; ++k) {
    const float phi = u01(rng) * 2.0f * kPi;
    const float cos_t = u01(rng) * 2.0f - 1.0f;
    const float sin_t = std::sqrt(std::max(0.0f, 1.0f - cos_t * cos_t));
    prot_dirs[k] = {sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t};
  }

  // Normalize clip plane normal if enabled.
  std::array<float, 3> hp_normal = cfg.clip_plane_normal;
  if (cfg.use_clip_plane) {
    const float nrm = std::sqrt(hp_normal[0] * hp_normal[0] +
                                hp_normal[1] * hp_normal[1] +
                                hp_normal[2] * hp_normal[2]);
    if (nrm > 1e-8f) {
      hp_normal[0] /= nrm;
      hp_normal[1] /= nrm;
      hp_normal[2] /= nrm;
    }
  }

  AdamState adam;
  adam.reset(centers.size());
  uint32_t last_dc_iter = 0;
  float last_total_loss = 0.0f;
  const auto& w = cfg.loss_weights;
  const size_t M = inside_samples.size();

  for (uint32_t it = 0; it < cfg.iterations; ++it) {
    const size_t N = centers.size();
    if (N == 0) break;

    std::vector<std::array<float, 3>> grad_c(N, {0.0f, 0.0f, 0.0f});
    std::vector<float> grad_r(N, 0.0f);
    float total_loss = 0.0f;

    // --- (a) Coverage loss ---
    if (w.coverage > 0.0f && M > 0) {
      float loss_cov = 0.0f;
      std::vector<float> cov_row(N);
      std::vector<float> dist_row(N);
      std::vector<float> softmax_w(N);
      const float scale_cov = w.coverage / (static_cast<float>(M) * mesh_extent_sq);

      for (size_t m = 0; m < M; ++m) {
        const auto& xm = inside_samples[m];
        float max_arg = -std::numeric_limits<float>::infinity();
        for (size_t n = 0; n < N; ++n) {
          const float ex = xm[0] - centers[n][0];
          const float ey = xm[1] - centers[n][1];
          const float ez = xm[2] - centers[n][2];
          const float d = std::sqrt(ex * ex + ey * ey + ez * ez + 1e-12f);
          dist_row[n] = d;
          cov_row[n] = d - radii[n];
          const float arg = -cov_row[n] / temperature;
          if (arg > max_arg) max_arg = arg;
        }
        float sum_exp = 0.0f;
        for (size_t n = 0; n < N; ++n) {
          const float e = std::exp((-cov_row[n] / temperature) - max_arg);
          softmax_w[n] = e;
          sum_exp += e;
        }
        const float soft_min = -temperature * (max_arg + std::log(std::max(sum_exp, 1e-30f)));
        if (soft_min > 0.0f) {
          loss_cov += soft_min * soft_min;
          const float dL_dsoft = 2.0f * soft_min * scale_cov;
          const float inv_sum = 1.0f / std::max(sum_exp, 1e-30f);
          for (size_t n = 0; n < N; ++n) {
            const float dsoft_dcov = softmax_w[n] * inv_sum;
            const float coeff = dL_dsoft * dsoft_dcov;
            const float inv_d = 1.0f / dist_row[n];
            // d(cov)/d(c_n) = (c_n - x_m) / dist
            grad_c[n][0] += coeff * (centers[n][0] - xm[0]) * inv_d;
            grad_c[n][1] += coeff * (centers[n][1] - xm[1]) * inv_d;
            grad_c[n][2] += coeff * (centers[n][2] - xm[2]) * inv_d;
            grad_r[n] -= coeff;
          }
        }
      }
      total_loss += w.coverage * (loss_cov / (static_cast<float>(M) * mesh_extent_sq));
    }

    // --- (b) Protrusion loss + (c) Tangency loss (batched SDF query) ---
    const size_t n_prot_pts = (w.protrusion > 0.0f) ? (N * K) : 0;
    const size_t n_tan_pts = (w.tangency > 0.0f) ? N : 0;
    std::vector<float> query_xyz((n_prot_pts + n_tan_pts) * 3);
    if (n_prot_pts > 0) {
      for (size_t n = 0; n < N; ++n) {
        for (uint32_t k = 0; k < K; ++k) {
          const size_t idx = n * K + k;
          query_xyz[3 * idx + 0] = centers[n][0] + radii[n] * prot_dirs[k][0];
          query_xyz[3 * idx + 1] = centers[n][1] + radii[n] * prot_dirs[k][1];
          query_xyz[3 * idx + 2] = centers[n][2] + radii[n] * prot_dirs[k][2];
        }
      }
    }
    if (n_tan_pts > 0) {
      for (size_t n = 0; n < N; ++n) {
        const size_t idx = n_prot_pts + n;
        query_xyz[3 * idx + 0] = centers[n][0];
        query_xyz[3 * idx + 1] = centers[n][1];
        query_xyz[3 * idx + 2] = centers[n][2];
      }
    }

    std::vector<float> q_sdf, q_grad;
    if (!query_xyz.empty()) {
      query_mesh_sdf_batch(mesh, backend, query_xyz, q_sdf, q_grad);
    }

    if (n_prot_pts > 0) {
      std::vector<float> per_sphere(N, 0.0f);
      std::vector<uint32_t> argmax_k(N, 0);
      float max_arg = -std::numeric_limits<float>::infinity();
      for (size_t n = 0; n < N; ++n) {
        float best_p = 0.0f;
        uint32_t best_k = 0;
        for (uint32_t k = 0; k < K; ++k) {
          const float s = q_sdf[n * K + k];
          const float pen = (s > 0.0f) ? (s * s) : 0.0f;
          if (pen > best_p) {
            best_p = pen;
            best_k = k;
          }
        }
        per_sphere[n] = best_p;
        argmax_k[n] = best_k;
        const float arg = best_p / temperature;
        if (arg > max_arg) max_arg = arg;
      }
      float sum_exp = 0.0f;
      std::vector<float> exp_vals(N);
      for (size_t n = 0; n < N; ++n) {
        exp_vals[n] = std::exp((per_sphere[n] / temperature) - max_arg);
        sum_exp += exp_vals[n];
      }
      const float soft_max = temperature * (max_arg + std::log(std::max(sum_exp, 1e-30f)));
      total_loss += w.protrusion * (soft_max / mesh_extent_sq);

      const float inv_sum = 1.0f / std::max(sum_exp, 1e-30f);
      const float scale_prot = w.protrusion / mesh_extent_sq;
      for (size_t n = 0; n < N; ++n) {
        const uint32_t k = argmax_k[n];
        const size_t idx = n * K + k;
        const float s = q_sdf[idx];
        if (s > 0.0f) {
          const float dL_du = scale_prot * (exp_vals[n] * inv_sum);
          const float dL_ds = dL_du * 2.0f * s;
          const float gx = q_grad[3 * idx + 0];
          const float gy = q_grad[3 * idx + 1];
          const float gz = q_grad[3 * idx + 2];
          grad_c[n][0] += dL_ds * gx;
          grad_c[n][1] += dL_ds * gy;
          grad_c[n][2] += dL_ds * gz;
          grad_r[n] += dL_ds * (gx * prot_dirs[k][0] +
                                gy * prot_dirs[k][1] +
                                gz * prot_dirs[k][2]);
        }
      }
    }

    if (n_tan_pts > 0) {
      float loss_tan = 0.0f;
      const float scale_tan = w.tangency / (static_cast<float>(N) * mesh_extent_sq);
      for (size_t n = 0; n < N; ++n) {
        const size_t idx = n_prot_pts + n;
        const float s = q_sdf[idx];
        const float abs_s = std::fabs(s);
        const float gap = abs_s - radii[n];
        if (gap > 0.0f) {
          loss_tan += gap * gap;
          const float dL_dgap = 2.0f * gap * scale_tan;
          const float sgn = (s >= 0.0f) ? 1.0f : -1.0f;
          grad_c[n][0] += dL_dgap * sgn * q_grad[3 * idx + 0];
          grad_c[n][1] += dL_dgap * sgn * q_grad[3 * idx + 1];
          grad_c[n][2] += dL_dgap * sgn * q_grad[3 * idx + 2];
          grad_r[n] -= dL_dgap;
        }
      }
      total_loss += w.tangency * (loss_tan / (static_cast<float>(N) * mesh_extent_sq));
    }

    // --- (d) Overlap penalty ---
    if (w.overlap > 0.0f && N > 1) {
      float loss_ovl = 0.0f;
      const float n_sq = static_cast<float>(N) * static_cast<float>(N);
      const float scale_ovl = w.overlap / (n_sq * mesh_extent);
      for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
          const float ex = centers[i][0] - centers[j][0];
          const float ey = centers[i][1] - centers[j][1];
          const float ez = centers[i][2] - centers[j][2];
          const float d = std::sqrt(ex * ex + ey * ey + ez * ez + 1e-12f);
          const float pen = (radii[i] + radii[j]) - d;
          if (pen > 0.0f) {
            // Pair (i,j) and (j,i) both contribute in full NxN mean.
            loss_ovl += 2.0f * pen;
            const float coeff = 2.0f * scale_ovl;
            const float inv_d = 1.0f / d;
            grad_c[i][0] -= coeff * ex * inv_d;
            grad_c[i][1] -= coeff * ey * inv_d;
            grad_c[i][2] -= coeff * ez * inv_d;
            grad_c[j][0] += coeff * ex * inv_d;
            grad_c[j][1] += coeff * ey * inv_d;
            grad_c[j][2] += coeff * ez * inv_d;
            grad_r[i] += coeff;
            grad_r[j] += coeff;
          }
        }
      }
      total_loss += w.overlap * (loss_ovl / (n_sq * mesh_extent));
    }

    // --- (e) Half-plane loss ---
    if (cfg.use_clip_plane && w.halfplane > 0.0f) {
      float loss_hp = 0.0f;
      const float scale_hp = w.halfplane / static_cast<float>(N);
      for (size_t n = 0; n < N; ++n) {
        const float signed_dist =
            centers[n][0] * hp_normal[0] +
            centers[n][1] * hp_normal[1] +
            centers[n][2] * hp_normal[2] - cfg.clip_plane_offset;
        const float clr = signed_dist - radii[n] - cfg.clip_plane_buffer;
        if (clr < 0.0f) {
          const float viol = -clr;
          loss_hp += viol * viol;
          const float dL_dviol = 2.0f * viol * scale_hp;
          grad_c[n][0] -= dL_dviol * hp_normal[0];
          grad_c[n][1] -= dL_dviol * hp_normal[1];
          grad_c[n][2] -= dL_dviol * hp_normal[2];
          grad_r[n] += dL_dviol;
        }
      }
      total_loss += w.halfplane * (loss_hp / static_cast<float>(N));
    }

    last_total_loss = total_loss;

    // --- Gradient clipping + Adam update ---
    clip_grad_norm_vec3(grad_c, cfg.grad_clip_norm);
    clip_grad_norm_scalar(grad_r, cfg.grad_clip_norm);

    ++adam.step;
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(adam.step));
    const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(adam.step));

    for (size_t n = 0; n < N; ++n) {
      for (int a = 0; a < 3; ++a) {
        const float g = grad_c[n][a];
        adam.m_c[n][a] = beta1 * adam.m_c[n][a] + (1.0f - beta1) * g;
        adam.v_c[n][a] = beta2 * adam.v_c[n][a] + (1.0f - beta2) * g * g;
        const float m_hat = adam.m_c[n][a] / bc1;
        const float v_hat = adam.v_c[n][a] / bc2;
        centers[n][a] -= cfg.center_lr * m_hat / (std::sqrt(v_hat) + eps);
      }
      const float gr = grad_r[n];
      adam.m_r[n] = beta1 * adam.m_r[n] + (1.0f - beta1) * gr;
      adam.v_r[n] = beta2 * adam.v_r[n] + (1.0f - beta2) * gr * gr;
      const float mr_hat = adam.m_r[n] / bc1;
      const float vr_hat = adam.v_r[n] / bc2;
      radii[n] = std::max(1e-6f, radii[n] - cfg.radius_lr * mr_hat / (std::sqrt(vr_hat) + eps));
    }

    // --- Periodic density control (prune + add) ---
    if (cfg.density_control_interval > 0 &&
        it > 0 &&
        (it - last_dc_iter) >= cfg.density_control_interval) {
      bool changed = false;

      // Prune small spheres (keep at least 1 largest sphere)
      std::vector<size_t> keep;
      size_t best_idx = 0;
      for (size_t n = 0; n < radii.size(); ++n) {
        if (radii[n] > radii[best_idx]) best_idx = n;
        if (radii[n] >= radius_threshold) keep.push_back(n);
      }
      if (keep.empty()) keep.push_back(best_idx);
      if (keep.size() < radii.size()) {
        std::vector<std::array<float, 3>> nc;
        std::vector<float> nr;
        nc.reserve(keep.size());
        nr.reserve(keep.size());
        for (size_t idx : keep) {
          nc.push_back(centers[idx]);
          nr.push_back(radii[idx]);
        }
        centers = std::move(nc);
        radii = std::move(nr);
        changed = true;
      }

      // Add spheres in poorly covered regions
      if (centers.size() < max_spheres && !centers.empty()) {
        std::vector<std::pair<float, size_t>> poor;
        for (size_t m = 0; m < M; ++m) {
          float min_c = std::numeric_limits<float>::infinity();
          for (size_t n = 0; n < centers.size(); ++n) {
            const float ex = inside_samples[m][0] - centers[n][0];
            const float ey = inside_samples[m][1] - centers[n][1];
            const float ez = inside_samples[m][2] - centers[n][2];
            const float c = std::sqrt(ex * ex + ey * ey + ez * ez) - radii[n];
            if (c < min_c) min_c = c;
          }
          if (min_c > coverage_threshold) {
            poor.emplace_back(min_c, m);
          }
        }
        if (!poor.empty()) {
          std::sort(poor.begin(), poor.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
          float min_r = *std::min_element(radii.begin(), radii.end());
          const float repel = min_r * 0.5f;
          const size_t space = max_spheres - centers.size();
          std::vector<std::array<float, 3>> added_pts;
          for (const auto& kv : poor) {
            if (added_pts.size() >= space) break;
            const auto& p = inside_samples[kv.second];
            bool too_close = false;
            for (const auto& c : centers) {
              const float ex = c[0] - p[0], ey = c[1] - p[1], ez = c[2] - p[2];
              if (std::sqrt(ex * ex + ey * ey + ez * ez) < repel) {
                too_close = true;
                break;
              }
            }
            if (too_close) continue;
            for (const auto& c : added_pts) {
              const float ex = c[0] - p[0], ey = c[1] - p[1], ez = c[2] - p[2];
              if (std::sqrt(ex * ex + ey * ey + ez * ez) < repel) {
                too_close = true;
                break;
              }
            }
            if (!too_close) {
              added_pts.push_back(p);
            }
          }
          if (!added_pts.empty()) {
            std::vector<float> add_xyz(added_pts.size() * 3);
            for (size_t i = 0; i < added_pts.size(); ++i) {
              add_xyz[3 * i + 0] = added_pts[i][0];
              add_xyz[3 * i + 1] = added_pts[i][1];
              add_xyz[3 * i + 2] = added_pts[i][2];
            }
            std::vector<float> add_sdf, add_grad;
            query_mesh_sdf_batch(mesh, backend, add_xyz, add_sdf, add_grad);
            for (size_t i = 0; i < added_pts.size(); ++i) {
              centers.push_back(added_pts[i]);
              radii.push_back(std::max(std::fabs(add_sdf[i]), 1e-4f));
            }
            changed = true;
          }
        }
      }

      if (changed) {
        adam.reset(centers.size());
      }
      last_dc_iter = it;
    }
  }

  // Final prune of tiny spheres.
  if (!radii.empty()) {
    std::vector<size_t> keep;
    size_t best_idx = 0;
    for (size_t n = 0; n < radii.size(); ++n) {
      if (radii[n] > radii[best_idx]) best_idx = n;
      if (radii[n] >= radius_threshold) keep.push_back(n);
    }
    if (keep.empty()) keep.push_back(best_idx);
    if (keep.size() < radii.size()) {
      std::vector<std::array<float, 3>> nc;
      std::vector<float> nr;
      for (size_t idx : keep) {
        nc.push_back(centers[idx]);
        nr.push_back(radii[idx]);
      }
      centers = std::move(nc);
      radii = std::move(nr);
    }
  }

  // Compute summary metrics (interior coverage fraction & max protrusion).
  size_t covered = 0;
  for (const auto& xm : inside_samples) {
    bool is_cov = false;
    for (size_t n = 0; n < centers.size(); ++n) {
      const float ex = xm[0] - centers[n][0];
      const float ey = xm[1] - centers[n][1];
      const float ez = xm[2] - centers[n][2];
      if (ex * ex + ey * ey + ez * ez <= radii[n] * radii[n]) {
        is_cov = true;
        break;
      }
    }
    if (is_cov) ++covered;
  }

  float max_prot = 0.0f;
  if (!centers.empty()) {
    std::vector<float> eval_xyz(centers.size() * K * 3);
    for (size_t n = 0; n < centers.size(); ++n) {
      for (uint32_t k = 0; k < K; ++k) {
        const size_t idx = n * K + k;
        eval_xyz[3 * idx + 0] = centers[n][0] + radii[n] * prot_dirs[k][0];
        eval_xyz[3 * idx + 1] = centers[n][1] + radii[n] * prot_dirs[k][1];
        eval_xyz[3 * idx + 2] = centers[n][2] + radii[n] * prot_dirs[k][2];
      }
    }
    std::vector<float> eval_sdf, eval_grad;
    query_mesh_sdf_batch(mesh, backend, eval_xyz, eval_sdf, eval_grad);
    for (float s : eval_sdf) {
      if (s > max_prot) max_prot = s;
    }
  }

  result.centers = std::move(centers);
  result.radii = std::move(radii);
  result.final_loss = last_total_loss;
  result.coverage_fraction = static_cast<float>(covered) / static_cast<float>(M);
  result.max_protrusion = max_prot;
  return result;
}

}  // namespace vkrobo
