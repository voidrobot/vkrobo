// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include "test_vulkan_env.h"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/robot_loader.h"

namespace {

template <typename T>
std::vector<T> read_bin(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::cerr << "Failed to open golden file: " << path << "\n";
    std::exit(2);
  }
  const std::streamsize bytes = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  std::vector<T> out(static_cast<std::size_t>(bytes) / sizeof(T));
  if (bytes > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), bytes)) {
    std::cerr << "Failed to read golden file: " << path << "\n";
    std::exit(2);
  }
  return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1.0e9f;
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

bool check_dynamics(const char* name, vkrobo::ComputeBackend& backend, const std::string& golden_dir) {
  const auto q = read_bin<float>(golden_dir + "/q.bin");
  const auto qd = read_bin<float>(golden_dir + "/qd.bin");
  const auto qdd = read_bin<float>(golden_dir + "/qdd.bin");
  const auto grad_tau = read_bin<float>(golden_dir + "/grad_tau.bin");
  const auto ref_tau = read_bin<float>(golden_dir + "/tau_out.bin");
  const auto ref_rnea_gq = read_bin<float>(golden_dir + "/rnea_grad_q.bin");
  const auto ref_rnea_gqd = read_bin<float>(golden_dir + "/rnea_grad_qd.bin");
  const auto ref_rnea_gqdd = read_bin<float>(golden_dir + "/rnea_grad_qdd.bin");
  const auto ref_M = read_bin<float>(golden_dir + "/mass_matrix.bin");
  const auto grad_M = read_bin<float>(golden_dir + "/grad_mass_matrix.bin");
  const auto ref_crba_gq = read_bin<float>(golden_dir + "/crba_grad_q.bin");

  const int B = 4;
  std::string err;

  // 1. RNEA forward (save_for_backward=true) + RNEA backward
  vkrobo::RneaOutput rnea_out;
  std::vector<float> fwd_cache;
  if (!backend.compute_rnea_forward(q, qd, qdd, B, true, &fwd_cache, rnea_out, err)) {
    std::cerr << "[" << name << "] compute_rnea_forward failed: " << err << "\n";
    return false;
  }
  std::vector<float> gq, gqd, gqdd;
  if (!backend.compute_rnea_backward(q, qd, fwd_cache, grad_tau, B, gq, gqd, gqdd, err)) {
    std::cerr << "[" << name << "] compute_rnea_backward failed: " << err << "\n";
    return false;
  }
  const float tau_err = max_abs_diff(rnea_out.tau, ref_tau);
  const float gq_err = max_abs_diff(gq, ref_rnea_gq);
  const float gqd_err = max_abs_diff(gqd, ref_rnea_gqd);
  const float gqdd_err = max_abs_diff(gqdd, ref_rnea_gqdd);
  std::cout << "[" << name << "] RNEA vs v0.9.0: tau=" << tau_err
            << " grad_q=" << gq_err << " grad_qd=" << gqd_err << " grad_qdd=" << gqdd_err << "\n";
  if (tau_err > 5.0e-4f || gq_err > 1.0e-3f || gqd_err > 1.0e-3f || gqdd_err > 1.0e-3f) {
    std::cerr << "[" << name << "] FAIL: RNEA backward exceeded tolerance\n";
    return false;
  }

  // 2. CRBA forward + CRBA backward
  std::vector<float> M, crba_gq;
  if (!backend.compute_crba_forward(q, B, M, err)) {
    std::cerr << "[" << name << "] compute_crba_forward failed: " << err << "\n";
    return false;
  }
  if (!backend.compute_crba_backward(q, grad_M, B, crba_gq, err)) {
    std::cerr << "[" << name << "] compute_crba_backward failed: " << err << "\n";
    return false;
  }
  const float M_err = max_abs_diff(M, ref_M);
  const float crba_gq_err = max_abs_diff(crba_gq, ref_crba_gq);
  std::cout << "[" << name << "] CRBA vs v0.9.0: M=" << M_err << " grad_q=" << crba_gq_err << "\n";
  if (M_err > 5.0e-4f || crba_gq_err > 1.0e-3f) {
    std::cerr << "[" << name << "] FAIL: CRBA exceeded tolerance\n";
    return false;
  }
  return true;
}

bool check_urdf_and_reducer(const vkrobo::RobotArtifact& franka, const std::string& dual_dir) {
  std::string err;

  // 1. Direct C++ URDF loader test (2-DoF RR planar arm)
  const std::string urdf_path = "/tmp/vkrobo_phase5d_2dof.urdf";
  {
    std::ofstream ofs(urdf_path);
    ofs << R"(<robot name="two_dof">
  <link name="base_link"><inertial><mass value="1.0"/><origin xyz="0 0 0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="link1"><inertial><mass value="1.0"/><origin xyz="0.5 0 0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="link2"><inertial><mass value="1.0"/><origin xyz="0.5 0 0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="ee"/>
  <joint name="j1" type="revolute"><parent link="base_link"/><child link="link1"/><origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14" velocity="2.0" effort="50"/></joint>
  <joint name="j2" type="revolute"><parent link="link1"/><child link="link2"/><origin xyz="1.0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14" velocity="2.0" effort="50"/></joint>
  <joint name="j_ee" type="fixed"><parent link="link2"/><child link="ee"/><origin xyz="1.0 0 0" rpy="0 0 0"/></joint>
</robot>)";
  }
  vkrobo::RobotArtifact urdf_art;
  vkrobo::UrdfLoadOptions uopts;
  uopts.tool_frames = {"ee"};
  if (!vkrobo::load_robot_from_urdf(urdf_path, uopts, urdf_art, err)) {
    std::cerr << "load_robot_from_urdf failed: " << err << "\n";
    return false;
  }
  std::remove(urdf_path.c_str());
  if (urdf_art.num_dof != 2 || urdf_art.num_links != 4) {
    std::cerr << "FAIL: URDF loader unexpected dof/links\n";
    return false;
  }
  auto urdf_cpu = vkrobo::create_cpu_backend(urdf_art);
  vkrobo::KinematicsOutput ko;
  const float pi2 = 1.57079632679f;
  if (!urdf_cpu->compute_kinematics({0.0f, pi2}, 1, ko, err)) return false;
  // At q=(0, pi/2): ee = (1.0, 1.0, 0.0)
  if (std::fabs(ko.tool_positions[0] - 1.0f) > 1.0e-5f ||
      std::fabs(ko.tool_positions[1] - 1.0f) > 1.0e-5f ||
      std::fabs(ko.tool_positions[2]) > 1.0e-5f) {
    std::cerr << "FAIL: URDF FK mismatch: (" << ko.tool_positions[0] << ", "
              << ko.tool_positions[1] << ", " << ko.tool_positions[2] << ")\n";
    return false;
  }

  // 2. Runtime lock_robot_joints on Franka (lock joints 0 and 6)
  vkrobo::RobotArtifact locked_art;
  std::vector<std::int32_t> active_map;
  if (!vkrobo::lock_robot_joints(franka, {{0, 0.35f}, {6, -0.45f}}, locked_art, active_map, err)) {
    std::cerr << "lock_robot_joints failed: " << err << "\n";
    return false;
  }
  if (locked_art.num_dof != 5) return false;
  const std::vector<float> q_full{0.35f, -0.2f, 0.1f, -1.8f, 0.25f, 1.4f, -0.45f};
  const std::vector<float> q_red{-0.2f, 0.1f, -1.8f, 0.25f, 1.4f};
  auto cpu_full = vkrobo::create_cpu_backend(franka);
  auto cpu_lock = vkrobo::create_cpu_backend(locked_art);
  vkrobo::KinematicsOutput ko_full, ko_lock;
  if (!cpu_full->compute_kinematics(q_full, 1, ko_full, err) ||
      !cpu_lock->compute_kinematics(q_red, 1, ko_lock, err)) return false;
  const float lock_fk_err = max_abs_diff(ko_full.tool_positions, ko_lock.tool_positions);
  std::cout << "[RobotLoader] lock_robot_joints (7->5 DoF) FK err=" << lock_fk_err << "\n";
  if (lock_fk_err > 1.0e-5f) return false;

  // Verify kinematics_backward parity on locked_art (exercises rebuilt joint_links_data & influence bitmasks)
  std::vector<float> grad_pos(static_cast<std::size_t>(franka.num_tool_frames) * 3u, 0.0f);
  std::vector<float> grad_quat(static_cast<std::size_t>(franka.num_tool_frames) * 4u, 0.0f);
  std::vector<float> grad_sph(static_cast<std::size_t>(franka.num_spheres) * 4u, 0.0f);
  grad_pos[0] = 0.7f; grad_pos[1] = -0.4f; grad_pos[2] = 0.9f;
  grad_quat[0] = 0.1f; grad_quat[1] = -0.2f; grad_quat[2] = 0.3f; grad_quat[3] = -0.15f;
  vkrobo::KinematicsBackwardOutput kb_full, kb_lock;
  if (!cpu_full->compute_kinematics_backward(ko_full.cumul_transforms, grad_sph, grad_pos, grad_quat, 1, kb_full, err) ||
      !cpu_lock->compute_kinematics_backward(ko_lock.cumul_transforms, grad_sph, grad_pos, grad_quat, 1, kb_lock, err)) {
    std::cerr << "compute_kinematics_backward failed: " << err << "\n";
    return false;
  }
  float lock_bwd_err = 0.0f;
  for (int i = 0; i < locked_art.num_dof; ++i) {
    lock_bwd_err = std::max(lock_bwd_err, std::fabs(kb_full.grad_q[static_cast<std::size_t>(active_map[i])] - kb_lock.grad_q[i]));
  }
  std::cout << "[RobotLoader] lock_robot_joints (7->5 DoF) BWD grad_q err=" << lock_bwd_err << "\n";
  if (lock_bwd_err > 1.0e-5f) return false;

  // 3. KinematicsReducer on dual_ur10e_artifact (12 DoF -> 6 DoF for tool frame 0)
  vkrobo::RobotArtifact dual;
  if (!vkrobo::load_robot_artifact(dual_dir, dual, err)) {
    std::cerr << "load dual_ur10e_artifact failed: " << err << "\n";
    return false;
  }
  vkrobo::ReducedKinematics rk;
  if (!vkrobo::KinematicsReducer::reduce_dof(dual, {0}, true, rk, err)) {
    std::cerr << "KinematicsReducer::reduce_dof failed: " << err << "\n";
    return false;
  }
  std::cout << "[KinematicsReducer] dual_ur10e reduced " << dual.num_dof
            << " -> " << rk.artifact.num_dof << " DoF\n";
  if (rk.artifact.num_dof >= dual.num_dof) return false;
  std::vector<float> r_q(static_cast<std::size_t>(rk.artifact.num_dof), 0.25f);
  std::vector<float> recon_q;
  if (!vkrobo::KinematicsReducer::reconstruct_joint_state(rk, r_q, 1, recon_q, err)) return false;
  auto cpu_dual = vkrobo::create_cpu_backend(dual);
  auto cpu_rk = vkrobo::create_cpu_backend(rk.artifact);
  vkrobo::KinematicsOutput ko_d, ko_r;
  if (!cpu_dual->compute_kinematics(recon_q, 1, ko_d, err) ||
      !cpu_rk->compute_kinematics(r_q, 1, ko_r, err)) return false;
  float rk_err = 0.0f;
  for (int i = 0; i < 3; ++i) rk_err = std::max(rk_err, std::fabs(ko_d.tool_positions[i] - ko_r.tool_positions[i]));
  std::cout << "[KinematicsReducer] reduced vs full FK err=" << rk_err << "\n";
  if (rk_err > 1.0e-5f) return false;

  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "Usage: phase5d_golden_test <franka_artifact> <dyn_ext_dir> <golden_dir> <dual_ur10e_dir> <spirv_dir>\n";
    return 2;
  }
  vkrobo::RobotArtifact franka;
  std::string err;
  if (!vkrobo::load_robot_artifact(argv[1], franka, err) ||
      !vkrobo::load_robot_dynamics_extension(argv[2], franka, err)) {
    std::cerr << "Failed to load Franka artifact/dynamics: " << err << "\n";
    return 1;
  }

  auto cpu = vkrobo::create_cpu_backend(franka);
  if (!check_dynamics("CPU", *cpu, argv[3])) return 1;

#if VKROBO_HAS_VULKAN
  auto vk = vkrobo::create_vulkan_backend(franka, argv[5], vkrobo_test::enable_vulkan_validation(), err);
  if (!vk) {
    std::cerr << "create_vulkan_backend failed: " << err << "\n";
    return 1;
  }
  if (!check_dynamics("Vulkan", *vk, argv[3])) return 1;
  if (vk->validation_error_count() != 0u) {
    std::cerr << "FAIL: Vulkan validation errors = " << vk->validation_error_count() << "\n";
    return 1;
  }
  std::cout << "[Vulkan] validation_error_count = 0\n";
#endif

  if (!check_urdf_and_reducer(franka, argv[4])) return 1;
  std::cout << "PASS: Phase 5-D CRBA / RNEA Backward / URDF Loader / KinematicsReducer Test\n";
  return 0;
}
