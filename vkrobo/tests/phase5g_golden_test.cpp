#include <cmath>
#include "test_vulkan_env.h"
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/control_utilities.h"
#include "vkrobo/mesh_bvh.h"

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

bool near(float a, float b, float tol = 1e-5f) {
  return std::fabs(a - b) <= tol;
}

vkrobo::MeshBvh make_box_mesh(float hx, float hy, float hz) {
  std::vector<float> verts = {
      -hx, -hy, -hz,  hx, -hy, -hz,  hx,  hy, -hz, -hx,  hy, -hz,
      -hx, -hy,  hz,  hx, -hy,  hz,  hx,  hy,  hz, -hx,  hy,  hz,
  };
  std::vector<std::int32_t> tris = {
      0, 2, 1, 0, 3, 2,  // -Z
      4, 5, 6, 4, 6, 7,  // +Z
      0, 1, 5, 0, 5, 4,  // -Y
      2, 3, 7, 2, 7, 6,  // +Y
      0, 4, 7, 0, 7, 3,  // -X
      1, 2, 6, 1, 6, 5,  // +X
  };
  vkrobo::MeshBvh bvh;
  std::string err;
  require(bvh.build(verts, tris, err), "Box MeshBvh build failed: " + err);
  return bvh;
}

void test_joint_state_filter() {
  vkrobo::JointFilterConfig cfg;
  cfg.coeff = {0.25f, 0.5f, 0.75f, 1.0f};
  cfg.dt = 0.05f;
  cfg.control_space = vkrobo::ControlSpaceMode::kAcceleration;
  vkrobo::JointStateFilter filter(cfg);

  vkrobo::FilteredJointState s0;
  s0.position = {1.0f, -2.0f};
  s0.velocity = {0.0f, 0.4f};
  s0.acceleration = {0.0f, 0.0f};
  s0.jerk = {0.0f, 0.0f};

  auto out0 = filter.filter_joint_state(s0);
  require(near(out0.position[0], 1.0f) && near(out0.position[1], -2.0f),
          "JointStateFilter initial state copy mismatch");

  vkrobo::FilteredJointState s1;
  s1.position = {3.0f, 2.0f};
  s1.velocity = {2.0f, 0.0f};
  s1.acceleration = {4.0f, -4.0f};
  s1.jerk = {1.0f, -1.0f};
  auto out1 = filter.filter_joint_state(s1);
  // pos: 0.25*3 + 0.75*1 = 1.5; vel: 0.5*2 + 0.5*0 = 1.0; acc: 0.75*4 = 3.0
  require(near(out1.position[0], 1.5f), "JointStateFilter EMA position mismatch");
  require(near(out1.velocity[0], 1.0f), "JointStateFilter EMA velocity mismatch");
  require(near(out1.acceleration[0], 3.0f), "JointStateFilter EMA acceleration mismatch");
  require(near(out1.jerk[0], 1.0f), "JointStateFilter EMA jerk mismatch");

  // Acceleration integration: v += a*dt, p += v*dt
  auto acc_out = filter.integrate_action({2.0f, -2.0f});
  // v0 = 1.0 + 2.0*0.05 = 1.1; p0 = 1.5 + 1.1*0.05 = 1.555
  require(near(acc_out.velocity[0], 1.1f), "JointStateFilter integrate_acc velocity mismatch");
  require(near(acc_out.position[0], 1.555f), "JointStateFilter integrate_acc position mismatch");
  require(near(acc_out.jerk[0], 0.0f), "JointStateFilter integrate_acc jerk zeroing mismatch");

  // Position integration (non-teleport computes finite-diff velocity)
  auto pos_out = filter.integrate_pos({1.655f, -1.0f});
  require(near(pos_out.velocity[0], 2.0f, 1e-4f),
          "JointStateFilter integrate_pos velocity mismatch");

  filter.reset();
  require(!filter.has_state(), "JointStateFilter reset failed");
  std::cout << "[PASS] JointStateFilter (EMA + acc/vel/pos/jerk integration)\n";
}

void test_trajectory_execution_manager() {
  vkrobo::TrajectoryExecutionManager mgr(/*interpolation_steps=*/4, /*start=*/1, /*end=*/5);
  require(!mgr.has_valid_action_buffer(), "Empty manager should not have valid buffer");
  require(!mgr.has_valid_next_command(), "Empty manager should not have valid next command");

  const uint32_t dof = 2;
  const uint32_t H = 8;
  const uint32_t A = 4;
  std::vector<float> state_pos(H * dof);
  for (uint32_t t = 0; t < H; ++t) {
    state_pos[2 * t + 0] = static_cast<float>(t) * 0.1f;
    state_pos[2 * t + 1] = -static_cast<float>(t) * 0.2f;
  }
  std::vector<float> actions(A * dof);
  for (uint32_t a = 0; a < A; ++a) {
    actions[2 * a + 0] = static_cast<float>(a + 1);
    actions[2 * a + 1] = static_cast<float>(a + 10);
  }

  mgr.update_state_action_buffers(dof, H, state_pos, A, actions);
  require(mgr.has_valid_action_buffer(), "Manager should have valid buffer after update");

  auto seq = mgr.get_command_sequence();
  require(seq.size() == 4 * dof && near(seq[0], 0.1f) && near(seq[6], 0.4f),
          "get_command_sequence slice mismatch");

  for (uint32_t k = 0; k < 4; ++k) {
    require(mgr.has_valid_next_command(), "Expected valid next command");
    auto cmd = mgr.get_next_command();
    require(near(cmd.position[0], static_cast<float>(k + 1) * 0.1f),
            "get_next_command cursor mismatch");
  }
  require(!mgr.has_valid_next_command(), "Cursor should exhaust after interpolation_steps");

  // Cursor == 4 -> shift = 4 / 4 = 1
  auto shifted = mgr.get_shifted_action_buffer();
  require(shifted.size() == actions.size(), "Shifted buffer size mismatch");
  require(near(shifted[0], 2.0f) && near(shifted[4], 4.0f) && near(shifted[6], 4.0f),
          "Shifted action buffer roll+pad mismatch");

  std::cout << "[PASS] TrajectoryExecutionManager (cursor, sequence, shifted receding buffer)\n";
}

void test_safe_deceleration_trajectory() {
  vkrobo::SafeDecelerationConfig cfg;
  cfg.action_horizon = 25;
  cfg.dt = 0.02f;
  cfg.max_deceleration = 8.0f;
  cfg.profile = vkrobo::DecelerationProfile::kExponential;

  // Moving state -> monotonic deceleration without sign reversal
  vkrobo::FilteredJointState moving;
  moving.position = {0.5f, -0.3f, 0.1f};
  moving.velocity = {1.2f, -0.8f, 0.0f};
  moving.acceleration = {0.5f, -0.2f, 0.0f};

  auto decel = vkrobo::prepare_safe_deceleration_trajectory(moving, cfg);
  require(decel.used_deceleration, "Expected deceleration mode for moving robot");
  for (uint32_t t = 0; t < cfg.action_horizon; ++t) {
    const float v0 = decel.velocities[3 * t + 0];
    const float v1 = decel.velocities[3 * t + 1];
    const float v2 = decel.velocities[3 * t + 2];
    require(v0 >= -1e-6f, "Joint 0 velocity reversed sign during deceleration");
    require(v1 <= 1e-6f, "Joint 1 velocity reversed sign during deceleration");
    require(near(v2, 0.0f), "Stationary joint 2 should remain at zero velocity");
  }
  const float v0_end = decel.velocities[3 * (cfg.action_horizon - 1) + 0];
  const float v1_end = decel.velocities[3 * (cfg.action_horizon - 1) + 1];
  require(std::fabs(v0_end) < std::fabs(moving.velocity[0]) &&
              std::fabs(v1_end) < std::fabs(moving.velocity[1]),
          "Deceleration failed to reduce joint velocity magnitude");

  // Stationary state -> static hold fallback
  vkrobo::FilteredJointState still;
  still.position = {0.2f, -0.4f};
  still.velocity = {0.0f, 0.0f};
  auto hold = vkrobo::prepare_safe_deceleration_trajectory(still, cfg);
  require(!hold.used_deceleration, "Expected static hold for stationary robot");
  require(near(hold.positions[2 * (cfg.action_horizon - 1) + 0], 0.2f),
          "Static hold position drifted");

  std::cout << "[PASS] prepare_safe_deceleration_trajectory (v0: 1.2 -> " << v0_end
            << ", v1: -0.8 -> " << v1_end << ")\n";
}

void test_morphit_sphere_fit(const std::string& label, vkrobo::ComputeBackend* backend) {
  // Elongated link box: 0.30 x 0.10 x 0.10 m
  vkrobo::MeshBvh box = make_box_mesh(0.15f, 0.05f, 0.05f);

  vkrobo::MorphItConfig cfg;
  cfg.num_spheres = 8;
  cfg.num_inside_samples = 256;
  cfg.iterations = 80;
  cfg.density_control_interval = 25;
  cfg.loss_weights.protrusion_samples = 32;
  cfg.use_clip_plane = true;
  cfg.clip_plane_normal = {0.0f, 0.0f, 1.0f};
  cfg.clip_plane_offset = -0.08f;
  cfg.clip_plane_buffer = 0.01f;
  cfg.seed = 123;

  auto res = vkrobo::morphit_sphere_fit(box, cfg, backend);
  std::cout << "[INFO] MorphIt (" << label << "): spheres=" << res.centers.size()
            << " coverage=" << res.coverage_fraction
            << " max_protrusion=" << res.max_protrusion
            << " final_loss=" << res.final_loss << "\n";

  require(!res.centers.empty(), label + ": MorphIt returned zero spheres");
  require(res.coverage_fraction >= 0.65f,
          label + ": MorphIt coverage too low: " + std::to_string(res.coverage_fraction));
  require(res.max_protrusion <= 0.03f,
          label + ": MorphIt protrusion too high: " + std::to_string(res.max_protrusion));
  for (size_t i = 0; i < res.centers.size(); ++i) {
    require(res.radii[i] > 1e-4f, label + ": invalid sphere radius");
    // Verify clip plane clearance (dot(n, c) - r >= offset)
    const float min_z = res.centers[i][2] - res.radii[i];
    require(min_z >= cfg.clip_plane_offset - 0.015f,
            label + ": sphere violated clip plane");
  }
  std::cout << "[PASS] MorphIt (" << label << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: phase5g_golden_test <robot_artifact_dir> <spirv_dir>\n";
    return 2;
  }

  test_joint_state_filter();
  test_trajectory_execution_manager();
  test_safe_deceleration_trajectory();

  // CPU MorphIt
  test_morphit_sphere_fit("CPU", nullptr);

#if VKROBO_HAS_VULKAN
  // Vulkan MorphIt (using Phase 5-A compute_mesh_sdf)
  vkrobo::RobotArtifact artifact;
  std::string err;
  require(vkrobo::load_robot_artifact(argv[1], artifact, err),
          "load_robot_artifact failed: " + err);
  auto vk = vkrobo::create_vulkan_backend(artifact, argv[2], vkrobo_test::enable_vulkan_validation(), err);
  require(vk != nullptr, "Failed to create Vulkan backend: " + err);
  test_morphit_sphere_fit("Vulkan", vk.get());

  const auto val_err = vk->validation_error_count();
  std::cout << "[INFO] Vulkan validation_error_count=" << val_err << "\n";
  require(val_err == 0u, "Vulkan validation errors detected");
#endif

  std::cout << "=== Phase 5-G Golden Test: ALL PASS ===\n";
  return 0;
}
