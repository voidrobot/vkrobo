// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/trajectory_types.h"

namespace vkrobo {

// Matches upstream TIMEOPT_CONTROL_COUNT (trajectory_timeopt.h:19).
inline constexpr std::int32_t kTimeOptControlCount = 32;

struct TrajectoryTimeOptConfig {
  std::int32_t num_seeds = 4;
  std::int32_t num_knots = 16;          // [2, 1024]
  std::int32_t num_intervals = 511;     // >= 1 (512 nodes by default)
  std::int32_t max_iterations = 10;     // >= 1
  std::int32_t sample_count = 1000;     // [1, 1000000]
  float limit_scale = 0.95f;            // (0, 1]
  float jerk_limit_scale = 0.95f;       // (0, 1]
  bool reference_timing = true;

  // IPM solver & sampling tuning parameters.
  std::int32_t line_search_steps = 8;
  double hessian_regularization = 1.0e-6;
  float stationary_tolerance = 1.0e-7f;
  double validation_tolerance = 2.0e-5;
  double init_bound_margin = 1.0e-4;
  double initial_dual = 1.0e-4;
  double fraction_to_boundary = 0.995;
  double line_search_shrink = 0.5;
  std::int32_t sample_newton_iterations = 5;
};

struct TrajectoryTimeOptRequest {
  const float* knots = nullptr;              // [B, K, D]
  const float* start_position = nullptr;     // [B, D]
  const float* goal_position = nullptr;      // [B, D]
  const float* knot_dt = nullptr;            // [B] (required iff reference_timing == true)
  const float* start_velocity = nullptr;     // optional [B, D] (null if !reference_timing)
  const float* start_acceleration = nullptr; // optional [B, D]
  const float* start_jerk = nullptr;         // optional [B, D]
};

struct TrajectoryTimeOptResult {
  const float* timing_controls = nullptr;    // [B, 32]
  const float* time = nullptr;               // [B, num_intervals + 1]
  const float* duration = nullptr;           // [B]
  const float* position = nullptr;           // [B, num_intervals + 1, D]
  const float* velocity = nullptr;           // [B, num_intervals + 1, D]
  const float* acceleration = nullptr;       // [B, num_intervals + 1, D]
  const float* jerk = nullptr;               // [B, num_intervals + 1, D]
  const float* torque = nullptr;             // [B, num_intervals + 1, D]
  const float* uniform_duration = nullptr;   // [B]
  const std::uint8_t* success = nullptr;     // [B]
  const std::int32_t* status = nullptr;      // [B] 0=ok, 1=infeasible seed, 2=val fail, 3=invalid
};

struct TrajectoryTimeOptSamples {
  const float* position = nullptr;           // [B, sample_count, D]
  const float* velocity = nullptr;           // [B, sample_count, D]
  const float* acceleration = nullptr;       // [B, sample_count, D]
  const float* jerk = nullptr;               // [B, sample_count, D]
  const float* progress = nullptr;           // [B, sample_count]
};

// TrajOpt <-> TimeOpt output gather & spatial boundary reconstruction helpers
// (mirrors trajectory_timeopt_cuda.cu & timeopt_output_test.cpp).
void gather_timeopt_output(
    const float* in_pos,
    const float* in_vel,
    const float* in_acc,
    const float* in_jerk,
    const float* in_dt,
    const float* in_duration,
    const std::int32_t* in_count,
    const float* in_timing_controls,
    const std::uint8_t* in_success,
    std::int32_t selected_seed,
    std::int32_t batch_size,
    std::int32_t capacity,
    std::int32_t dof,
    float* out_pos,
    float* out_vel,
    float* out_acc,
    float* out_jerk,
    float* out_dt,
    float* out_duration,
    std::int32_t* out_count,
    float* out_timing_controls);

void gather_timeopt_spatial_controls(
    const float* in_knots,        // [B, K, D]
    const float* in_start_pos,    // [B, D]
    const float* in_start_vel,    // [B, D] or nullptr
    const float* in_start_acc,    // [B, D] or nullptr
    const float* in_goal_pos,     // [B, D]
    const float* in_knot_dt,      // [B]
    const std::uint8_t* in_success,
    std::int32_t selected_seed,
    std::int32_t batch_size,
    std::int32_t num_knots,
    std::int32_t dof,
    float* out_spatial_controls);  // [(K + 6) * D]

void scale_trajectory_derivatives(
    float* velocity,
    float* acceleration,
    float* jerk,
    std::int32_t count,
    float speed_scale);

// Schema validation helper (rejects legacy v1/v2 table JSONs, mirrors test_trajectory_timeopt.py:187-208).
bool validate_timeopt_table_schema(std::int32_t schema_version, std::string& error_out);

class TrajectoryTimeOpt final {
 public:
  TrajectoryTimeOpt(
      const RobotArtifact& artifact,
      ComputeBackend& backend,
      const TrajectoryTimeOptConfig& config = {});

  const TrajectoryTimeOptConfig& config() const noexcept { return config_; }
  std::int32_t num_dof() const noexcept { return dof_; }

  TrajectoryTimeOptResult timeopt(const TrajectoryTimeOptRequest& request);
  TrajectoryTimeOptSamples sample(const float* times, std::int32_t sample_count = -1);

  bool update_links_inertial(const LinkInertialUpdates& updates, std::string& error_out);

 private:
  void precompute_tables();

  RobotArtifact artifact_;
  ComputeBackend& backend_;
  TrajectoryTimeOptConfig config_;
  std::int32_t dof_ = 0;
  std::int32_t spans_ = 0;
  std::int32_t points_ = 0;
  bool has_solved_ = false;

  std::vector<float> v_lim_;
  std::vector<float> a_lim_;
  std::vector<float> j_lim_;
  std::vector<float> tau_lo_;
  std::vector<float> tau_hi_;

  // Collocation points s in [0, 1] and 32-control clamped cubic B-spline basis
  std::vector<float> coll_s_;
  std::vector<std::int32_t> coll_timing_first_;  // first active control in [0..28]
  std::vector<float> coll_N0_;                   // [points * 4]
  std::vector<float> coll_N1_;                   // [points * 4]
  std::vector<float> coll_N2_;                   // [points * 4]

  // 6-point Gauss-Legendre quadrature tables over num_intervals
  std::vector<float> gl_nodes_;                  // [6] in [0, 1]
  std::vector<float> gl_weights_;                // [6] sum = 1
  std::vector<std::int32_t> gl_int_first_;       // [num_intervals * 6]
  std::vector<float> gl_int_N0_;                 // [num_intervals * 6 * 4]

  // Reusable per-call scratch buffers (avoids 15+ MB malloc/page-fault churn per timeopt() call)
  std::vector<float> scratch_path_q_;
  std::vector<float> scratch_path_qp_;
  std::vector<float> scratch_path_qpp_;
  std::vector<float> scratch_path_qppp_;
  std::vector<float> scratch_rnea_q_;
  std::vector<float> scratch_rnea_qd_;
  std::vector<float> scratch_rnea_qdd_;
  struct SeedScratch {
    std::vector<float> dyn_g;
    std::vector<float> dyn_a;
    std::vector<float> dyn_b;
    std::vector<double> rows_data;  // flat [pd * 18]: a_v[4], a_a[4], a_t[4], a_j[4], t_hi, t_lo
    std::vector<std::uint8_t> rows_skip;
    std::vector<double> sl_rows;
    std::vector<double> dual_rows;
    std::vector<double> aff_prod_rows;
    std::vector<double> dd_rows;
    std::vector<double> cand_sl_rows;
    std::vector<double> z_cache;
    std::vector<double> sqrt_bx_cache;
    std::vector<double> c_half_cache;
    std::vector<double> cj_cache;
  };
  std::vector<SeedScratch> seed_scratch_;

  // Last solve persistent spatial controls & outputs
  std::vector<float> last_spatial_controls_;     // [B, K + 6, D]
  std::vector<float> last_timing_controls_;      // [B, 32]
  std::vector<float> last_time_;                 // [B, num_intervals + 1]
  std::vector<float> last_duration_;             // [B]
  std::vector<float> last_uniform_duration_;     // [B]
  std::vector<float> last_pos_;                  // [B, num_intervals + 1, D]
  std::vector<float> last_vel_;                  // [B, num_intervals + 1, D]
  std::vector<float> last_acc_;                  // [B, num_intervals + 1, D]
  std::vector<float> last_jerk_;                 // [B, num_intervals + 1, D]
  std::vector<float> last_torque_;               // [B, num_intervals + 1, D]
  std::vector<std::uint8_t> last_success_;       // [B]
  std::vector<std::int32_t> last_status_;        // [B]
  std::vector<std::uint8_t> last_stationary_;    // [B]

  // Last sample outputs
  std::vector<float> sample_pos_;
  std::vector<float> sample_vel_;
  std::vector<float> sample_acc_;
  std::vector<float> sample_jerk_;
  std::vector<float> sample_progress_;
};

}  // namespace vkrobo
