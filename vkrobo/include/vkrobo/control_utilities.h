#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "vkrobo/compute_backend.h"
#include "vkrobo/mesh_bvh.h"

namespace vkrobo {

// ---------------------------------------------------------------------------
// 1. JointStateFilter (online EMA filter + action integration)
// ---------------------------------------------------------------------------

struct JointFilterCoeff {
  float position = 0.5f;
  float velocity = 0.5f;
  float acceleration = 0.5f;
  float jerk = 0.5f;
};

enum class ControlSpaceMode : uint32_t {
  kAcceleration = 0,
  kVelocity = 1,
  kPosition = 2,
  kJerk = 3,
};

struct JointFilterConfig {
  JointFilterCoeff coeff{};
  float dt = 0.02f;
  ControlSpaceMode control_space = ControlSpaceMode::kAcceleration;
  bool enable = true;
  bool teleport_mode = false;
};

struct FilteredJointState {
  std::vector<float> position;
  std::vector<float> velocity;
  std::vector<float> acceleration;
  std::vector<float> jerk;
};

class JointStateFilter {
 public:
  explicit JointStateFilter(const JointFilterConfig& cfg = {});

  FilteredJointState filter_joint_state(const FilteredJointState& raw_state);

  FilteredJointState integrate_action(const std::vector<float>& action,
                                      const FilteredJointState* override_state = nullptr,
                                      float dt_override = -1.0f);
  FilteredJointState integrate_jerk(const std::vector<float>& qddd_des,
                                    const FilteredJointState* override_state = nullptr,
                                    float dt_override = -1.0f);
  FilteredJointState integrate_acc(const std::vector<float>& qdd_des,
                                   const FilteredJointState* override_state = nullptr,
                                   float dt_override = -1.0f);
  FilteredJointState integrate_vel(const std::vector<float>& qd_des,
                                   const FilteredJointState* override_state = nullptr,
                                   float dt_override = -1.0f);
  FilteredJointState integrate_pos(const std::vector<float>& q_des,
                                   const FilteredJointState* override_state = nullptr,
                                   float dt_override = -1.0f);

  void reset();
  bool has_state() const { return has_state_; }
  const FilteredJointState& current_state() const { return cmd_state_; }
  const JointFilterConfig& config() const { return cfg_; }

 private:
  void assign_state(const FilteredJointState& state);

  JointFilterConfig cfg_{};
  bool has_state_ = false;
  FilteredJointState cmd_state_{};
};

// ---------------------------------------------------------------------------
// 2. TrajectoryExecutionManager (receding-horizon command buffer cursor)
// ---------------------------------------------------------------------------

class TrajectoryExecutionManager {
 public:
  explicit TrajectoryExecutionManager(uint32_t interpolation_steps,
                                      uint32_t command_start_idx = 0,
                                      uint32_t command_end_idx = 0);

  // state_trajectory: [horizon * dof], action_trajectory: [n_actions * dof]
  void update_state_action_buffers(uint32_t dof,
                                   uint32_t state_horizon,
                                   const std::vector<float>& state_positions,
                                   uint32_t action_horizon,
                                   const std::vector<float>& action_trajectory,
                                   const std::vector<float>& state_velocities = {},
                                   const std::vector<float>& state_accelerations = {});

  bool has_valid_action_buffer() const;
  bool has_valid_next_command() const;

  // Returns next joint state at (command_start_idx + current_command_idx) and increments cursor.
  FilteredJointState get_next_command();

  // Returns flattened [len * dof] position sequence over [command_start_idx, command_end_idx).
  std::vector<float> get_command_sequence() const;

  // Returns shifted action buffer [action_horizon * dof] rolled left by (cursor / interp_steps)
  // with tail padded by the last action.
  std::vector<float> get_shifted_action_buffer() const;

  const std::vector<float>& action_buffer() const { return action_trajectory_; }
  uint32_t current_command_index() const { return current_command_idx_; }
  uint32_t interpolation_steps() const { return interpolation_steps_; }

 private:
  uint32_t interpolation_steps_ = 1;
  uint32_t command_start_idx_ = 0;
  uint32_t command_end_idx_ = 2;
  uint32_t current_command_idx_ = 0;
  uint32_t dof_ = 0;
  uint32_t state_horizon_ = 0;
  uint32_t action_horizon_ = 0;
  std::vector<float> state_positions_;
  std::vector<float> state_velocities_;
  std::vector<float> state_accelerations_;
  std::vector<float> action_trajectory_;
};

// ---------------------------------------------------------------------------
// 3. MPC Safe Deceleration Trajectory (prepare_safe_deceleration_trajectory)
// ---------------------------------------------------------------------------

enum class DecelerationProfile : uint32_t {
  kLinear = 0,
  kExponential = 1,
  kSmooth = 2,
};

struct SafeDecelerationConfig {
  uint32_t action_horizon = 16;
  float dt = 0.02f;
  float max_deceleration = 10.0f;
  float deceleration_time = 0.5f;
  float max_deceleration_time = 1.0f;
  DecelerationProfile profile = DecelerationProfile::kExponential;
  bool use_deceleration_on_failure = true;
};

struct SafeDecelerationResult {
  bool used_deceleration = false;
  // Flattened [action_horizon * dof]
  std::vector<float> positions;
  std::vector<float> velocities;
  std::vector<float> accelerations;
};

SafeDecelerationResult prepare_safe_deceleration_trajectory(
    const FilteredJointState& current_state,
    const SafeDecelerationConfig& cfg);

// ---------------------------------------------------------------------------
// 4. MorphIt Sphere Fitting (optimization-based robot link sphere packing)
// ---------------------------------------------------------------------------

struct MorphItLossWeights {
  float coverage = 1000.0f;
  float protrusion = 10.0f;
  float tangency = 1.0f;
  float overlap = 0.1f;
  float halfplane = 1000.0f;
  uint32_t protrusion_samples = 128;
};

struct MorphItConfig {
  uint32_t num_spheres = 16;
  uint32_t num_inside_samples = 512;
  uint32_t iterations = 150;
  float center_lr = 0.005f;
  float radius_lr = 0.001f;
  float grad_clip_norm = 1.0f;
  MorphItLossWeights loss_weights{};

  uint32_t density_control_interval = 20;
  float radius_threshold_ratio = 0.01f;
  float coverage_threshold_ratio = 0.05f;
  uint32_t max_spheres = 0;  // 0 -> max(num_spheres, 300)
  float temperature_ratio = 0.01f;
  uint32_t interior_sample_max_attempts = 4;

  bool use_clip_plane = false;
  std::array<float, 3> clip_plane_normal = {0.0f, 0.0f, 1.0f};
  float clip_plane_offset = 0.0f;
  float clip_plane_buffer = 0.02f;

  uint32_t seed = 42;
};

struct MorphItResult {
  std::vector<std::array<float, 3>> centers;
  std::vector<float> radii;
  float final_loss = 0.0f;
  float coverage_fraction = 0.0f;  // Fraction of interior samples inside at least one sphere
  float max_protrusion = 0.0f;     // Max positive SDF on sampled sphere surface points
};

// Fits spheres inside `mesh` using MorphIt optimization.
// If `backend` is non-null, mesh SDF queries are executed on `backend` (CPU or Vulkan);
// otherwise `mesh.query_sdf` is used directly on CPU.
// If `init_centers` / `init_radii` are empty, interior farthest-point seeding is used.
MorphItResult morphit_sphere_fit(
    const MeshBvh& mesh,
    const MorphItConfig& cfg,
    ComputeBackend* backend = nullptr,
    const std::vector<std::array<float, 3>>& init_centers = {},
    const std::vector<float>& init_radii = {});

}  // namespace vkrobo
