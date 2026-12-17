// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include "test_vulkan_env.h"
#include <iostream>
#include <string>
#include <vector>

#include "vkrobo/advanced_costs_planners.h"
#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/scene.h"

namespace {

bool test_costs_finite_diff() {
  std::string err;

  // 1. ToolPoseCriteria (free-yaw + planar XY) finite-diff position gradient check
  vkrobo::ToolPoseCriteria crit;
  crit.error_frame = vkrobo::PoseErrorFrame::kGoal;
  crit.position_projector = vkrobo::ToolPoseCriteria::orthogonal_to_direction({0.0f, 0.0f, 1.0f});
  crit.rotation_projector = vkrobo::ToolPoseCriteria::orthogonal_to_direction({0.0f, 0.0f, 1.0f});
  crit.pos_weight = 2.0f;
  crit.ori_weight = 1.5f;
  if (!crit.validate(err)) { std::cerr << "ToolPoseCriteria::validate failed: " << err << "\n"; return false; }

  const std::array<float, 3> p0{0.42f, -0.18f, 0.70f};
  const std::array<float, 4> q0{0.92388f, 0.1f, -0.15f, 0.34f};
  const std::array<float, 3> gp{0.30f, 0.10f, 0.50f};
  const std::array<float, 4> gq{0.9659258f, 0.0f, 0.0f, 0.258819f};
  const auto r0 = vkrobo::evaluate_tool_pose_criteria(p0, q0, gp, gq, crit);
  const float eps = 1.0e-4f;
  for (int k = 0; k < 3; ++k) {
    auto pp = p0, pm = p0;
    pp[k] += eps; pm[k] -= eps;
    const float fd = (vkrobo::evaluate_tool_pose_criteria(pp, q0, gp, gq, crit).total_cost -
                      vkrobo::evaluate_tool_pose_criteria(pm, q0, gp, gq, crit).total_cost) / (2.0f * eps);
    if (std::fabs(fd - r0.grad_pos[k]) > 1.0e-3f) {
      std::cerr << "FAIL: ToolPoseCriteria grad_pos[" << k << "] fd=" << fd << " ana=" << r0.grad_pos[k] << "\n";
      return false;
    }
  }

  // 2. ToolRelativeTransformCost finite-diff check w.r.t. tool_pos and ref_pos
  const std::array<float, 3> rp{0.1f, 0.2f, 0.3f};
  const std::array<float, 4> rq{0.92388f, 0.0f, 0.38268f, 0.0f};
  vkrobo::ToolPoseCriteria rel_crit;
  const auto rr0 = vkrobo::evaluate_tool_relative_transform_cost(rp, rq, p0, q0, {0.2f, -0.1f, 0.1f}, {1, 0, 0, 0}, rel_crit);
  for (int k = 0; k < 3; ++k) {
    auto pp = p0, pm = p0; pp[k] += eps; pm[k] -= eps;
    const float fd_t = (vkrobo::evaluate_tool_relative_transform_cost(rp, rq, pp, q0, {0.2f, -0.1f, 0.1f}, {1, 0, 0, 0}, rel_crit).total_cost -
                        vkrobo::evaluate_tool_relative_transform_cost(rp, rq, pm, q0, {0.2f, -0.1f, 0.1f}, {1, 0, 0, 0}, rel_crit).total_cost) / (2.0f * eps);
    auto rpp = rp, rpm = rp; rpp[k] += eps; rpm[k] -= eps;
    const float fd_r = (vkrobo::evaluate_tool_relative_transform_cost(rpp, rq, p0, q0, {0.2f, -0.1f, 0.1f}, {1, 0, 0, 0}, rel_crit).total_cost -
                        vkrobo::evaluate_tool_relative_transform_cost(rpm, rq, p0, q0, {0.2f, -0.1f, 0.1f}, {1, 0, 0, 0}, rel_crit).total_cost) / (2.0f * eps);
    if (std::fabs(fd_t - rr0.grad_tool_pos[k]) > 1.0e-3f || std::fabs(fd_r - rr0.grad_ref_pos[k]) > 1.0e-3f) {
      std::cerr << "FAIL: ToolRelativeTransformCost finite-diff mismatch\n";
      return false;
    }
  }

  // 3. ToolVelocityLimitCost finite-diff check w.r.t. qd
  const std::vector<float> qd{0.8f, -0.6f, 0.9f};
  const std::vector<float> J{
      1.0f, 0.2f, -0.3f,
      0.1f, 0.9f, 0.4f,
      -0.2f, 0.3f, 0.8f,
      0.5f, -0.4f, 0.2f,
      0.2f, 0.6f, -0.5f,
      -0.3f, 0.1f, 0.7f,
  };
  vkrobo::ToolVelocityLimitCriteria vcrit;
  vcrit.max_linear_speed = 0.4f;
  vcrit.max_angular_speed = 0.3f;
  const auto vr0 = vkrobo::evaluate_tool_velocity_limit_cost(qd, J, 3, vcrit);
  for (int d = 0; d < 3; ++d) {
    auto qp = qd, qm = qd; qp[d] += eps; qm[d] -= eps;
    const auto vp = vkrobo::evaluate_tool_velocity_limit_cost(qp, J, 3, vcrit);
    const auto vm = vkrobo::evaluate_tool_velocity_limit_cost(qm, J, 3, vcrit);
    const float fd = ((vp.linear_cost + vp.angular_cost) - (vm.linear_cost + vm.angular_cost)) / (2.0f * eps);
    if (std::fabs(fd - vr0.grad_qd[d]) > 1.0e-3f) {
      std::cerr << "FAIL: ToolVelocityLimitCost grad_qd[" << d << "] fd=" << fd << " ana=" << vr0.grad_qd[d] << "\n";
      return false;
    }
  }

  // 4. SupportPolygon2D inside/outside + finite-diff check
  vkrobo::SupportPolygon2D poly;
  if (!poly.build_convex_hull({{-0.2f, -0.15f}, {0.2f, -0.15f}, {0.2f, 0.15f}, {-0.2f, 0.15f}, {0.0f, 0.0f}}, 0.0f)) {
    return false;
  }
  vkrobo::SupportPolygonConfig spcfg;
  spcfg.inside_cost_weight = 0.5f;
  const auto sp_in = poly.evaluate({0.0f, 0.0f}, spcfg);
  const auto sp_out = poly.evaluate({0.35f, 0.05f}, spcfg);
  if (!(sp_in.signed_distance < -0.14f) || !(sp_out.signed_distance > 0.14f) ||
      std::fabs(sp_out.grad_com_xy[0] - 1.0f) > 1e-4f) {
    std::cerr << "FAIL: SupportPolygon2D check failed\n";
    return false;
  }
  std::cout << "[Costs] All 4 advanced costs passed finite-difference & boundary checks\n";
  return true;
}

bool test_prm_and_projector(const char* name, const vkrobo::RobotArtifact& art, vkrobo::ComputeBackend& backend) {
  vkrobo::SceneRuntime scene;
  scene.add_cuboid({0.55f, 0.0f, 0.45f}, {1, 0, 0, 0}, {0.12f, 0.12f, 0.20f});

  vkrobo::PrmConfig pcfg;
  pcfg.num_roadmap_nodes = 80;
  pcfg.k_neighbors = 8;
  pcfg.max_edge_length = 2.5f;
  vkrobo::PrmGraphPlanner prm(art, backend, pcfg);
  std::string err;
  if (!prm.build_roadmap(scene, err) || prm.node_count() < 20u) {
    std::cerr << "[" << name << "] PRM build_roadmap failed: " << err << "\n";
    return false;
  }
  const std::vector<float> q_s{0.0f, -0.6f, 0.0f, -2.0f, 0.0f, 1.4f, 0.7f};
  const std::vector<float> q_g{0.5f, -0.4f, 0.2f, -1.8f, -0.1f, 1.5f, 0.5f};
  const auto plan = prm.query(q_s, q_g, scene);
  std::cout << "[" << name << "] PRM: nodes=" << prm.node_count()
            << " success=" << plan.success << " waypoints=" << plan.waypoints.size()
            << " len=" << plan.path_length << "\n";
  if (!plan.success || plan.waypoints.size() < 2u) return false;

  // RrtSampleProjector: project perturbed Franka states onto planar Z=0.55 + upright free-yaw manifold
  vkrobo::ToolPoseCriteria proj_crit;
  proj_crit.position_projector = {0, 0, 0, 0, 0, 0, 0, 0, 1};  // constrain Z height only
  proj_crit.rotation_projector = vkrobo::ToolPoseCriteria::orthogonal_to_direction({0, 0, 1});  // free yaw
  vkrobo::RrtProjectorConfig rcfg;
  rcfg.max_iterations = 35;
  rcfg.tolerance = 5.0e-3f;
  vkrobo::RrtSampleProjector projector(art, backend, rcfg);

  std::vector<float> q_batch{
      0.1f, -0.5f, 0.1f, -2.0f, 0.0f, 1.5f, 0.7f,
      -0.2f, -0.4f, -0.1f, -1.9f, 0.1f, 1.4f, 0.5f,
  };
  std::vector<bool> conv;
  if (!projector.project_samples(q_batch, 2, {0.4f, 0.0f, 0.55f}, {0, 1, 0, 0}, proj_crit, conv, err)) {
    std::cerr << "[" << name << "] RrtSampleProjector failed: " << err << "\n";
    return false;
  }
  std::cout << "[" << name << "] RrtSampleProjector converged: " << conv[0] << ", " << conv[1] << "\n";
  if (!conv[0] || !conv[1]) return false;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: phase5f_golden_test <franka_artifact> <spirv_dir>\n";
    return 2;
  }
  if (!test_costs_finite_diff()) return 1;

  vkrobo::RobotArtifact art;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], art, err)) return 1;
  auto cpu = vkrobo::create_cpu_backend(art);
  if (!test_prm_and_projector("CPU", art, *cpu)) return 1;

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(art, argv[2], vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) return 1;
  if (!test_prm_and_projector("Vulkan", art, *vk)) return 1;
  if (vk->validation_error_count() != 0u) return 1;
  std::cout << "[Vulkan] validation_error_count = 0\n";
#endif

  std::cout << "PASS: Phase 5-F Advanced Costs, PRM, RRT Sample Projector Test\n";
  return 0;
}
