// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/advanced_costs_planners.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>

#include "vkrobo/compute_backend.h"

namespace vkrobo {
namespace {

using Vec3 = std::array<float, 3>;
using Quat = std::array<float, 4>;

inline Vec3 mat3_vec(const std::array<float, 9>& M, const Vec3& v) noexcept {
  return {
      M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
      M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
      M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
  };
}

inline Vec3 mat3T_vec(const std::array<float, 9>& M, const Vec3& v) noexcept {
  return {
      M[0] * v[0] + M[3] * v[1] + M[6] * v[2],
      M[1] * v[0] + M[4] * v[1] + M[7] * v[2],
      M[2] * v[0] + M[5] * v[1] + M[8] * v[2],
  };
}

inline Quat norm_quat(const Quat& q) noexcept {
  const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!(n > 1.0e-12f)) return {1, 0, 0, 0};
  return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

inline Quat quat_conj(const Quat& q) noexcept { return {q[0], -q[1], -q[2], -q[3]}; }

inline Quat quat_mul(const Quat& a, const Quat& b) noexcept {
  return {
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  };
}

inline Vec3 quat_rot(const Quat& q, const Vec3& v) noexcept {
  const float tx = 2.0f * (q[2] * v[2] - q[3] * v[1]);
  const float ty = 2.0f * (q[3] * v[0] - q[1] * v[2]);
  const float tz = 2.0f * (q[1] * v[1] - q[2] * v[0]);
  return {
      v[0] + q[0] * tx + (q[2] * tz - q[3] * ty),
      v[1] + q[0] * ty + (q[3] * tx - q[1] * tz),
      v[2] + q[0] * tz + (q[1] * ty - q[2] * tx),
  };
}

inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

bool solve_spd(const std::vector<double>& A, const std::vector<double>& b, int n, std::vector<double>& x) {
  std::vector<double> L(static_cast<std::size_t>(n * n), 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[i * n + j];
      for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (!(s > 1.0e-12) || !std::isfinite(s)) return false;
        L[i * n + j] = std::sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  }
  std::vector<double> y(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
    y[i] = s / L[i * n + i];
  }
  x.assign(static_cast<std::size_t>(n), 0.0);
  for (int i = n - 1; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
    x[i] = s / L[i * n + i];
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}

}  // namespace

// --- 1. ToolPoseCriteria ---
std::array<float, 9> ToolPoseCriteria::orthogonal_to_direction(const std::array<float, 3>& dir) {
  const float n = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
  if (!(n > 1.0e-8f)) return {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const float ux = dir[0] / n, uy = dir[1] / n, uz = dir[2] / n;
  return {
      1.0f - ux * ux, -ux * uy, -ux * uz,
      -uy * ux, 1.0f - uy * uy, -uy * uz,
      -uz * ux, -uz * uy, 1.0f - uz * uz,
  };
}

bool ToolPoseCriteria::validate(std::string& error_out) const {
  auto check_proj = [&](const std::array<float, 9>& P, const char* name) -> bool {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(P[r * 3 + c]) || std::fabs(P[r * 3 + c] - P[c * 3 + r]) > 1.0e-4f) {
          error_out = std::string(name) + " must be finite and symmetric";
          return false;
        }
        float pp = 0.0f;
        for (int k = 0; k < 3; ++k) pp += P[r * 3 + k] * P[k * 3 + c];
        if (std::fabs(pp - P[r * 3 + c]) > 1.0e-4f) {
          error_out = std::string(name) + " must be idempotent";
          return false;
        }
      }
    }
    return true;
  };
  if (!check_proj(position_projector, "position_projector") ||
      !check_proj(rotation_projector, "rotation_projector")) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(position_axis_scale[i]) || !(position_axis_scale[i] > 0.0f) ||
        !std::isfinite(rotation_axis_scale[i]) || !(rotation_axis_scale[i] > 0.0f)) {
      error_out = "axis_scale must be finite and strictly positive";
      return false;
    }
  }
  if (!std::isfinite(pos_tolerance) || !std::isfinite(ori_tolerance) ||
      pos_tolerance < 0.0f || ori_tolerance < 0.0f) {
    error_out = "tolerances must be finite and non-negative";
    return false;
  }
  if (!std::isfinite(pos_weight) || !std::isfinite(ori_weight) ||
      pos_weight < 0.0f || ori_weight < 0.0f) {
    error_out = "weights must be finite and non-negative";
    return false;
  }
  return true;
}

ToolPoseCriteriaResult evaluate_tool_pose_criteria(
    const std::array<float, 3>& cur_pos,
    const std::array<float, 4>& cur_quat_wxyz,
    const std::array<float, 3>& goal_pos,
    const std::array<float, 4>& goal_quat_wxyz,
    const ToolPoseCriteria& criteria) {
  ToolPoseCriteriaResult res;
  const Quat qc = norm_quat(cur_quat_wxyz);
  const Quat qg = norm_quat(goal_quat_wxyz);
  const Quat qg_inv = quat_conj(qg);

  // Position error in error_frame
  Vec3 dp_w{cur_pos[0] - goal_pos[0], cur_pos[1] - goal_pos[1], cur_pos[2] - goal_pos[2]};
  Vec3 dp_f = (criteria.error_frame == PoseErrorFrame::kGoal) ? quat_rot(qg_inv, dp_w) : dp_w;
  Vec3 dp_p = mat3_vec(criteria.position_projector, dp_f);
  Vec3 dp_s{
      dp_p[0] * criteria.position_axis_scale[0],
      dp_p[1] * criteria.position_axis_scale[1],
      dp_p[2] * criteria.position_axis_scale[2],
  };
  const float p_norm = std::sqrt(dp_s[0] * dp_s[0] + dp_s[1] * dp_s[1] + dp_s[2] * dp_s[2]);
  res.pos_distance = p_norm;
  float pos_cost = 0.0f;
  if (p_norm > criteria.pos_tolerance && p_norm > 1.0e-8f) {
    const float excess = p_norm - criteria.pos_tolerance;
    pos_cost = 0.5f * criteria.pos_weight * excess * excess;
    const float factor = criteria.pos_weight * excess / p_norm;
    Vec3 g_s{
        factor * dp_s[0] * criteria.position_axis_scale[0],
        factor * dp_s[1] * criteria.position_axis_scale[1],
        factor * dp_s[2] * criteria.position_axis_scale[2],
    };
    Vec3 g_f = mat3T_vec(criteria.position_projector, g_s);
    res.grad_pos = (criteria.error_frame == PoseErrorFrame::kGoal) ? quat_rot(qg, g_f) : g_f;
  }

  // Orientation error: 2 * vec(q_cur * conj(q_goal)) in WORLD, or 2 * vec(conj(q_goal) * q_cur) in GOAL
  Quat qe = (criteria.error_frame == PoseErrorFrame::kGoal) ? quat_mul(qg_inv, qc) : quat_mul(qc, qg_inv);
  const float sgn = (qe[0] < 0.0f) ? -1.0f : 1.0f;
  Vec3 dr_f{2.0f * sgn * qe[1], 2.0f * sgn * qe[2], 2.0f * sgn * qe[3]};
  Vec3 dr_p = mat3_vec(criteria.rotation_projector, dr_f);
  Vec3 dr_s{
      dr_p[0] * criteria.rotation_axis_scale[0],
      dr_p[1] * criteria.rotation_axis_scale[1],
      dr_p[2] * criteria.rotation_axis_scale[2],
  };
  const float r_norm = std::sqrt(dr_s[0] * dr_s[0] + dr_s[1] * dr_s[1] + dr_s[2] * dr_s[2]);
  res.ori_distance = r_norm;
  float ori_cost = 0.0f;
  if (r_norm > criteria.ori_tolerance && r_norm > 1.0e-8f) {
    const float excess = r_norm - criteria.ori_tolerance;
    ori_cost = 0.5f * criteria.ori_weight * excess * excess;
    const float factor = criteria.ori_weight * excess / r_norm;
    Vec3 g_s{
        factor * dr_s[0] * criteria.rotation_axis_scale[0],
        factor * dr_s[1] * criteria.rotation_axis_scale[1],
        factor * dr_s[2] * criteria.rotation_axis_scale[2],
    };
    Vec3 g_f = mat3T_vec(criteria.rotation_projector, g_s);
    res.grad_ang = (criteria.error_frame == PoseErrorFrame::kGoal) ? quat_rot(qg, g_f) : g_f;
  }

  res.total_cost = pos_cost + ori_cost;
  return res;
}

// --- 2. ToolRelativeTransformCost ---
ToolRelativeTransformResult evaluate_tool_relative_transform_cost(
    const std::array<float, 3>& ref_pos,
    const std::array<float, 4>& ref_quat_wxyz,
    const std::array<float, 3>& tool_pos,
    const std::array<float, 4>& tool_quat_wxyz,
    const std::array<float, 3>& target_rel_pos,
    const std::array<float, 4>& target_rel_quat_wxyz,
    const ToolPoseCriteria& criteria) {
  const Quat qr = norm_quat(ref_quat_wxyz);
  const Quat qt = norm_quat(tool_quat_wxyz);
  const Quat qr_inv = quat_conj(qr);

  const Vec3 diff_w{tool_pos[0] - ref_pos[0], tool_pos[1] - ref_pos[1], tool_pos[2] - ref_pos[2]};
  const Vec3 p_rel = quat_rot(qr_inv, diff_w);
  const Quat q_rel = quat_mul(qr_inv, qt);

  const ToolPoseCriteriaResult sub = evaluate_tool_pose_criteria(
      p_rel, q_rel, target_rel_pos, target_rel_quat_wxyz, criteria);

  ToolRelativeTransformResult out;
  out.total_cost = sub.total_cost;
  out.pos_distance = sub.pos_distance;
  out.ori_distance = sub.ori_distance;

  // Map relative-frame gradients back to world-frame gradients of tool & ref
  const Vec3 g_pos_w = quat_rot(qr, sub.grad_pos);
  const Vec3 g_ang_w = quat_rot(qr, sub.grad_ang);
  out.grad_tool_pos = g_pos_w;
  out.grad_tool_ang = g_ang_w;
  out.grad_ref_pos = {-g_pos_w[0], -g_pos_w[1], -g_pos_w[2]};
  // d(R_ref^T (p_tool - p_ref))/d(w_ref) = -R_ref^T (w_ref x diff_w) -> torque = diff_w x g_pos_w
  const Vec3 lever = cross3(diff_w, g_pos_w);
  out.grad_ref_ang = {-g_ang_w[0] - lever[0], -g_ang_w[1] - lever[1], -g_ang_w[2] - lever[2]};
  return out;
}

// --- 3. ToolVelocityLimitCost ---
ToolVelocityLimitResult evaluate_tool_velocity_limit_cost(
    const std::vector<float>& qd,
    const std::vector<float>& tool_jacobian,
    std::int32_t num_dof,
    const ToolVelocityLimitCriteria& criteria) {
  ToolVelocityLimitResult res;
  res.grad_qd.assign(static_cast<std::size_t>(std::max(0, num_dof)), 0.0f);
  if (num_dof <= 0 || qd.size() != static_cast<std::size_t>(num_dof) ||
      tool_jacobian.size() != static_cast<std::size_t>(6 * num_dof)) {
    return res;
  }

  Vec3 v_lin{0, 0, 0}, v_ang{0, 0, 0};
  for (int d = 0; d < num_dof; ++d) {
    v_lin[0] += tool_jacobian[0 * num_dof + d] * qd[d];
    v_lin[1] += tool_jacobian[1 * num_dof + d] * qd[d];
    v_lin[2] += tool_jacobian[2 * num_dof + d] * qd[d];
    v_ang[0] += tool_jacobian[3 * num_dof + d] * qd[d];
    v_ang[1] += tool_jacobian[4 * num_dof + d] * qd[d];
    v_ang[2] += tool_jacobian[5 * num_dof + d] * qd[d];
  }

  auto eval_3d = [&](const Vec3& v, const std::array<float, 9>& P, const Vec3& sc,
                     float vmax, float w, float& cost_o, float& viol_o, Vec3& g_twist) {
    const Vec3 vp = mat3_vec(P, v);
    const Vec3 vs{vp[0] * sc[0], vp[1] * sc[1], vp[2] * sc[2]};
    const float spd = std::sqrt(vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2]);
    viol_o = std::max(0.0f, spd - vmax);
    if (viol_o > 0.0f && spd > 1.0e-8f) {
      cost_o = 0.5f * w * viol_o * viol_o;
      const float f = w * viol_o / spd;
      const Vec3 gs{f * vs[0] * sc[0], f * vs[1] * sc[1], f * vs[2] * sc[2]};
      g_twist = mat3T_vec(P, gs);
    } else {
      cost_o = 0.0f;
      g_twist = {0, 0, 0};
    }
  };

  Vec3 g_lin{0, 0, 0}, g_ang{0, 0, 0};
  eval_3d(v_lin, criteria.linear_projector, criteria.linear_axis_scale,
          criteria.max_linear_speed, criteria.linear_weight, res.linear_cost, res.linear_violation, g_lin);
  eval_3d(v_ang, criteria.angular_projector, criteria.angular_axis_scale,
          criteria.max_angular_speed, criteria.angular_weight, res.angular_cost, res.angular_violation, g_ang);

  for (int d = 0; d < num_dof; ++d) {
    res.grad_qd[d] =
        tool_jacobian[0 * num_dof + d] * g_lin[0] +
        tool_jacobian[1 * num_dof + d] * g_lin[1] +
        tool_jacobian[2 * num_dof + d] * g_lin[2] +
        tool_jacobian[3 * num_dof + d] * g_ang[0] +
        tool_jacobian[4 * num_dof + d] * g_ang[1] +
        tool_jacobian[5 * num_dof + d] * g_ang[2];
  }
  return res;
}

// --- 4. SupportPolygon2D ---
bool SupportPolygon2D::build_convex_hull(const std::vector<std::array<float, 2>>& points_xy, float padding) {
  hull_.clear();
  if (points_xy.size() < 3u) return false;
  auto pts = points_xy;
  std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) {
    return (a[0] != b[0]) ? (a[0] < b[0]) : (a[1] < b[1]);
  });
  auto cross2 = [](const std::array<float, 2>& o, const std::array<float, 2>& a, const std::array<float, 2>& b) {
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  };
  std::vector<std::array<float, 2>> lower, upper;
  for (const auto& p : pts) {
    while (lower.size() >= 2u && cross2(lower[lower.size() - 2u], lower.back(), p) <= 0.0f) lower.pop_back();
    lower.push_back(p);
  }
  for (auto it = pts.rbegin(); it != pts.rend(); ++it) {
    while (upper.size() >= 2u && cross2(upper[upper.size() - 2u], upper.back(), *it) <= 0.0f) upper.pop_back();
    upper.push_back(*it);
  }
  lower.pop_back();
  upper.pop_back();
  hull_ = std::move(lower);
  hull_.insert(hull_.end(), upper.begin(), upper.end());
  if (hull_.size() < 3u) { hull_.clear(); return false; }

  if (padding != 0.0f) {
    float cx = 0.0f, cy = 0.0f;
    for (const auto& p : hull_) { cx += p[0]; cy += p[1]; }
    cx /= static_cast<float>(hull_.size());
    cy /= static_cast<float>(hull_.size());
    for (auto& p : hull_) {
      const float dx = p[0] - cx, dy = p[1] - cy;
      const float len = std::sqrt(dx * dx + dy * dy);
      if (len > 1.0e-6f) {
        const float new_len = std::max(0.0f, len - padding);
        p[0] = cx + dx * (new_len / len);
        p[1] = cy + dy * (new_len / len);
      }
    }
  }
  return true;
}

SupportPolygonResult SupportPolygon2D::evaluate(
    const std::array<float, 2>& com_xy,
    const SupportPolygonConfig& cfg) const noexcept {
  SupportPolygonResult res;
  const std::size_t n = hull_.size();
  if (n < 3u) return res;

  bool inside = true;
  float best_d2 = std::numeric_limits<float>::infinity();
  std::array<float, 2> best_cl = com_xy;
  std::array<float, 2> best_out_n{0.0f, 0.0f};

  for (std::size_t i = 0; i < n; ++i) {
    const auto& a = hull_[i];
    const auto& b = hull_[(i + 1u) % n];
    const float ex = b[0] - a[0], ey = b[1] - a[1];
    const float elen2 = ex * ex + ey * ey;
    // Outward normal for CCW polygon is (ey, -ex) / |e|
    const float cross_val = ex * (com_xy[1] - a[1]) - ey * (com_xy[0] - a[0]);
    if (cross_val < 0.0f) inside = false;

    const float t = (elen2 > 1.0e-12f)
                        ? std::clamp(((com_xy[0] - a[0]) * ex + (com_xy[1] - a[1]) * ey) / elen2, 0.0f, 1.0f)
                        : 0.0f;
    const float clx = a[0] + t * ex;
    const float cly = a[1] + t * ey;
    const float dx = com_xy[0] - clx, dy = com_xy[1] - cly;
    const float d2 = dx * dx + dy * dy;
    if (d2 < best_d2) {
      best_d2 = d2;
      best_cl = {clx, cly};
      const float el = std::sqrt(elen2);
      if (el > 1.0e-8f) best_out_n = {ey / el, -ex / el};
    }
  }

  const float dist = std::sqrt(best_d2);
  res.signed_distance = inside ? -dist : dist;
  std::array<float, 2> grad_sd = best_out_n;
  if (dist > 1.0e-6f) {
    const float sgn = inside ? -1.0f : 1.0f;
    grad_sd = {sgn * (com_xy[0] - best_cl[0]) / dist, sgn * (com_xy[1] - best_cl[1]) / dist};
  }

  // Matches cost_support_polygon.py:92-108
  if (cfg.inside_cost_weight > 0.0f && res.signed_distance < 0.0f) {
    const float val = cfg.margin_target + res.signed_distance;
    if (val > 0.0f) {
      res.cost = cfg.weight * cfg.inside_cost_weight * val;
      res.grad_com_xy = {
          cfg.weight * cfg.inside_cost_weight * grad_sd[0],
          cfg.weight * cfg.inside_cost_weight * grad_sd[1],
      };
    }
  } else if (res.signed_distance > 0.0f) {
    res.cost = cfg.weight * res.signed_distance;
    res.grad_com_xy = {cfg.weight * grad_sd[0], cfg.weight * grad_sd[1]};
  }
  return res;
}

// --- 5. PrmGraphPlanner ---
PrmGraphPlanner::PrmGraphPlanner(const RobotArtifact& artifact, ComputeBackend& backend, PrmConfig config)
    : artifact_(artifact), backend_(backend), cfg_(config) {
  if (!std::isfinite(cfg_.collision_tolerance) || cfg_.collision_tolerance < 0.0f ||
      !std::isfinite(cfg_.collision_eta) || cfg_.collision_eta < 0.0f ||
      !std::isfinite(cfg_.edge_check_step) || cfg_.edge_check_step <= 0.0f ||
      !std::isfinite(cfg_.max_edge_length) || cfg_.max_edge_length <= 0.0f ||
      cfg_.num_roadmap_nodes <= 0 || cfg_.k_neighbors <= 0 ||
      cfg_.max_sampling_attempt_multiplier <= 0 || cfg_.query_neighbor_multiplier <= 0) {
    throw std::invalid_argument("PrmGraphPlanner: invalid PrmConfig parameters");
  }
}

bool PrmGraphPlanner::is_state_valid(const std::vector<float>& q, const SceneRuntime& scene) const {
  KinematicsOutput ko;
  SelfCollisionOutput sco;
  SceneCollisionOutput wco;
  SceneCollisionOptions sopts;
  sopts.sum_distance = true;
  std::string err;
  if (!backend_.compute_kinematics(q, 1, ko, err)) return false;
  if (!backend_.compute_self_collision(ko.robot_spheres, 1, 1.0f, SelfCollisionMode::kMax, sco, err)) return false;
  if (!sco.distances.empty() && !(sco.distances[0] <= cfg_.collision_tolerance)) return false;
  if (!backend_.compute_scene_collision(ko.robot_spheres, 1, scene, 1.0f, cfg_.collision_eta, sopts, wco, err)) {
    return false;
  }
  return wco.distances.empty() || wco.distances[0] <= cfg_.collision_tolerance;
}

bool PrmGraphPlanner::is_edge_valid(
    const std::vector<float>& qa,
    const std::vector<float>& qb,
    const SceneRuntime& scene) const {
  const int D = artifact_.num_dof;
  float dist = 0.0f;
  for (int d = 0; d < D; ++d) dist += (qb[d] - qa[d]) * (qb[d] - qa[d]);
  dist = std::sqrt(dist);
  const float step_sz = (std::isfinite(cfg_.edge_check_step) && cfg_.edge_check_step > 1.0e-3f)
                            ? cfg_.edge_check_step
                            : 1.0e-3f;
  const double raw_steps = std::ceil(static_cast<double>(dist) / static_cast<double>(step_sz));
  const int steps = (!std::isfinite(raw_steps) || raw_steps >= 10000.0)
                        ? 10000
                        : std::max(2, static_cast<int>(raw_steps));
  std::vector<float> q_batch(static_cast<std::size_t>((steps - 1) * D));
  for (int s = 1; s < steps; ++s) {
    const float t = static_cast<float>(s) / static_cast<float>(steps);
    for (int d = 0; d < D; ++d) q_batch[(s - 1) * D + d] = qa[d] + t * (qb[d] - qa[d]);
  }
  KinematicsOutput ko;
  SelfCollisionOutput sco;
  SceneCollisionOutput wco;
  SceneCollisionOptions sopts;
  sopts.sum_distance = true;
  std::string err;
  const int B = steps - 1;
  if (!backend_.compute_kinematics(q_batch, B, ko, err)) return false;
  if (!backend_.compute_self_collision(ko.robot_spheres, B, 1.0f, SelfCollisionMode::kMax, sco, err)) return false;
  for (float v : sco.distances) if (!(v <= cfg_.collision_tolerance)) return false;
  if (!backend_.compute_scene_collision(ko.robot_spheres, B, scene, 1.0f, cfg_.collision_eta, sopts, wco, err)) {
    return false;
  }
  for (float v : wco.distances) if (!(v <= cfg_.collision_tolerance)) return false;
  return true;
}

bool PrmGraphPlanner::build_roadmap(const SceneRuntime& scene, std::string& error_out) {
  const int D = artifact_.num_dof;
  if (D <= 0 || artifact_.joint_position_bounds.size() != static_cast<std::size_t>(2 * D)) {
    error_out = "PrmGraphPlanner::build_roadmap: invalid artifact bounds";
    return false;
  }
  nodes_.clear();
  adj_.clear();
  std::mt19937 rng(cfg_.seed);
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);

  const std::int64_t max_attempts =
      static_cast<std::int64_t>(std::max<std::int32_t>(0, cfg_.num_roadmap_nodes)) *
      static_cast<std::int64_t>(std::max<std::int32_t>(1, cfg_.max_sampling_attempt_multiplier));
  std::vector<float> cand(static_cast<std::size_t>(D));
  for (std::int64_t att = 0; att < max_attempts && static_cast<int>(nodes_.size()) < cfg_.num_roadmap_nodes; ++att) {
    for (int d = 0; d < D; ++d) {
      const float lo = artifact_.joint_position_bounds[d];
      const float hi = artifact_.joint_position_bounds[D + d];
      cand[d] = lo + uni(rng) * (hi - lo);
    }
    if (is_state_valid(cand, scene)) {
      nodes_.push_back(cand);
    }
  }
  const int N = static_cast<int>(nodes_.size());
  adj_.resize(static_cast<std::size_t>(N));

  auto l2 = [&](const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += (a[d] - b[d]) * (a[d] - b[d]);
    return std::sqrt(s);
  };

  for (int i = 0; i < N; ++i) {
    std::vector<std::pair<float, int>> nbrs;
    nbrs.reserve(static_cast<std::size_t>(N));
    for (int j = i + 1; j < N; ++j) {
      const float d = l2(nodes_[i], nodes_[j]);
      if (d <= cfg_.max_edge_length) nbrs.push_back({d, j});
    }
    std::sort(nbrs.begin(), nbrs.end());
    const int lim = std::min(cfg_.k_neighbors, static_cast<int>(nbrs.size()));
    for (int k = 0; k < lim; ++k) {
      const int j = nbrs[k].second;
      if (is_edge_valid(nodes_[i], nodes_[j], scene)) {
        adj_[i].push_back({j, nbrs[k].first});
        adj_[j].push_back({i, nbrs[k].first});
      }
    }
  }
  return !nodes_.empty();
}

PrmPlanResult PrmGraphPlanner::query(
    const std::vector<float>& q_start,
    const std::vector<float>& q_goal,
    const SceneRuntime& scene) const {
  PrmPlanResult res;
  const int D = artifact_.num_dof;
  if (static_cast<int>(q_start.size()) != D || static_cast<int>(q_goal.size()) != D) {
    res.error = "PrmGraphPlanner::query: q_start/q_goal size mismatch";
    return res;
  }
  if (!is_state_valid(q_start, scene) || !is_state_valid(q_goal, scene)) {
    res.error = "PrmGraphPlanner::query: start or goal in collision";
    return res;
  }
  auto l2 = [&](const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0.0f;
    for (int d = 0; d < D; ++d) s += (a[d] - b[d]) * (a[d] - b[d]);
    return std::sqrt(s);
  };
  // Direct connection check first
  if (is_edge_valid(q_start, q_goal, scene)) {
    res.waypoints = {q_start, q_goal};
    res.path_length = l2(q_start, q_goal);
    res.success = true;
    return res;
  }

  const int N = static_cast<int>(nodes_.size());
  const int s_id = N;
  const int g_id = N + 1;
  auto graph = adj_;
  graph.resize(static_cast<std::size_t>(N + 2));

  auto connect_query_node = [&](int qid, const std::vector<float>& q) {
    std::vector<std::pair<float, int>> nbrs;
    for (int i = 0; i < N; ++i) nbrs.push_back({l2(q, nodes_[i]), i});
    std::sort(nbrs.begin(), nbrs.end());
    const std::int64_t lim64 =
        std::min<std::int64_t>(
            static_cast<std::int64_t>(std::max<std::int32_t>(0, cfg_.k_neighbors)) *
                static_cast<std::int64_t>(std::max<std::int32_t>(1, cfg_.query_neighbor_multiplier)),
            static_cast<std::int64_t>(N));
    const int lim = static_cast<int>(lim64);
    for (int k = 0; k < lim; ++k) {
      if (is_edge_valid(q, nodes_[nbrs[k].second], scene)) {
        graph[qid].push_back({nbrs[k].second, nbrs[k].first});
        graph[nbrs[k].second].push_back({qid, nbrs[k].first});
      }
    }
  };
  connect_query_node(s_id, q_start);
  connect_query_node(g_id, q_goal);

  // Dijkstra shortest path
  std::vector<float> dist(static_cast<std::size_t>(N + 2), std::numeric_limits<float>::infinity());
  std::vector<int> parent(static_cast<std::size_t>(N + 2), -1);
  using Item = std::pair<float, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
  dist[s_id] = 0.0f;
  pq.push({0.0f, s_id});
  while (!pq.empty()) {
    const auto [d, u] = pq.top();
    pq.pop();
    if (d > dist[u]) continue;
    if (u == g_id) break;
    for (const auto& [v, w] : graph[u]) {
      if (d + w < dist[v]) {
        dist[v] = d + w;
        parent[v] = u;
        pq.push({dist[v], v});
      }
    }
  }
  if (!std::isfinite(dist[g_id])) {
    res.error = "PrmGraphPlanner::query: no collision-free path found";
    return res;
  }

  std::vector<int> ids;
  for (int cur = g_id; cur != -1; cur = parent[cur]) ids.push_back(cur);
  std::reverse(ids.begin(), ids.end());
  for (int id : ids) {
    if (id == s_id) res.waypoints.push_back(q_start);
    else if (id == g_id) res.waypoints.push_back(q_goal);
    else res.waypoints.push_back(nodes_[id]);
  }
  res.path_length = dist[g_id];
  res.success = true;
  return res;
}

// --- 6. RrtSampleProjector ---
RrtSampleProjector::RrtSampleProjector(
    const RobotArtifact& artifact,
    ComputeBackend& backend,
    RrtProjectorConfig config)
    : artifact_(artifact), backend_(backend), cfg_(config) {}

bool RrtSampleProjector::project_samples(
    std::vector<float>& q_batch,
    std::int32_t batch_size,
    const std::array<float, 3>& goal_pos,
    const std::array<float, 4>& goal_quat_wxyz,
    const ToolPoseCriteria& criteria,
    std::vector<bool>& converged_out,
    std::string& error_out) const {
  const int D = artifact_.num_dof;
  if (batch_size <= 0 || q_batch.size() != static_cast<std::size_t>(batch_size * D)) {
    error_out = "RrtSampleProjector::project_samples: invalid dimensions";
    return false;
  }
  if (!criteria.validate(error_out)) return false;

  const int T = artifact_.num_tool_frames;
  if (T <= 0) {
    error_out = "RrtSampleProjector: artifact has no tool frames";
    return false;
  }
  if (artifact_.joint_position_bounds.size() != static_cast<std::size_t>(2 * D)) {
    error_out = "RrtSampleProjector: joint_position_bounds size mismatch";
    return false;
  }
  converged_out.assign(static_cast<std::size_t>(batch_size), false);

  for (int iter = 0; iter < cfg_.max_iterations; ++iter) {
    KinematicsOutput ko;
    if (!backend_.compute_kinematics(q_batch, batch_size, ko, error_out)) return false;
    bool all_conv = true;
    for (int b = 0; b < batch_size; ++b) {
      const std::size_t p_off = static_cast<std::size_t>(b * T) * 3u;
      const std::size_t q_off = static_cast<std::size_t>(b * T) * 4u;
      const std::size_t j_off = static_cast<std::size_t>(b * T) * 6u * static_cast<std::size_t>(D);
      const ToolPoseCriteriaResult ev = evaluate_tool_pose_criteria(
          {ko.tool_positions[p_off], ko.tool_positions[p_off + 1], ko.tool_positions[p_off + 2]},
          {ko.tool_quaternions_wxyz[q_off], ko.tool_quaternions_wxyz[q_off + 1],
           ko.tool_quaternions_wxyz[q_off + 2], ko.tool_quaternions_wxyz[q_off + 3]},
          goal_pos, goal_quat_wxyz, criteria);
      if (ev.total_cost <= 0.5f * cfg_.tolerance * cfg_.tolerance) {
        converged_out[b] = true;
        continue;
      }
      all_conv = false;

      // Damped Gauss-Newton step on projected 6D pose residual
      std::vector<double> JtJ(static_cast<std::size_t>(D * D), 0.0);
      std::vector<double> neg_g(static_cast<std::size_t>(D), 0.0);
      const float g6[6] = {ev.grad_pos[0], ev.grad_pos[1], ev.grad_pos[2],
                           ev.grad_ang[0], ev.grad_ang[1], ev.grad_ang[2]};
      for (int d = 0; d < D; ++d) {
        double gd = 0.0;
        for (int r = 0; r < 6; ++r) gd += ko.tool_jacobians[j_off + r * D + d] * g6[r];
        neg_g[d] = -gd;
      }
      for (int r = 0; r < 6; ++r) {
        for (int a = 0; a < D; ++a) {
          const double ja = ko.tool_jacobians[j_off + r * D + a];
          for (int c = 0; c < D; ++c) JtJ[a * D + c] += ja * ko.tool_jacobians[j_off + r * D + c];
        }
      }
      for (int d = 0; d < D; ++d) JtJ[d * D + d] += static_cast<double>(cfg_.damping);
      std::vector<double> dq;
      if (solve_spd(JtJ, neg_g, D, dq)) {
        for (int d = 0; d < D; ++d) {
          const float step = std::clamp(static_cast<float>(dq[d]), -cfg_.max_step, cfg_.max_step);
          const float lo = artifact_.joint_position_bounds[d];
          const float hi = artifact_.joint_position_bounds[D + d];
          q_batch[b * D + d] = std::clamp(q_batch[b * D + d] + step, lo, hi);
        }
      }
    }
    if (all_conv) break;
  }
  return true;
}

}  // namespace vkrobo
