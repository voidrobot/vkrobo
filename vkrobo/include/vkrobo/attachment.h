// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/trajectory_types.h"

namespace vkrobo {

class ComputeBackend;

// Rigid pose in wxyz quaternion convention (matches upstream scene.h Pose).
struct Pose {
  std::array<float, 3> position{0.0f, 0.0f, 0.0f};
  std::array<float, 4> quaternion{1.0f, 0.0f, 0.0f, 0.0f};  // w, x, y, z
};

// One collision sphere expressed in an object's local frame (matches attachment.h:14-17).
struct CollisionSphere {
  std::array<float, 3> center{0.0f, 0.0f, 0.0f};
  float radius = 0.0f;
};

// Collision geometry to install in preallocated sphere slots of one link (matches attachment.h:26-30).
struct SphereAttachment {
  std::string link_name{"attached_object"};
  Pose object_in_link{};
  std::vector<CollisionSphere> spheres;
};

// Triangle mesh in mesh-local frame for CPU sphere fitting (matches scene.h Mesh).
struct Mesh {
  std::vector<std::array<float, 3>> vertices;
  std::vector<std::array<std::int32_t, 3>> triangles;
  Pose pose{};  // Intentionally ignored by fit_spheres_to_mesh.
};

// Live shared robot collision & inertial state across IK, RRT, TrajOpt, and MotionPlanner.
// Mutations update in-place host vectors and synchronize ComputeBackend buffers immediately.
class SharedRobotModel final {
 public:
  SharedRobotModel(const RobotArtifact& artifact, ComputeBackend* backend = nullptr);

  const RobotArtifact& artifact() const noexcept { return artifact_; }
  ComputeBackend* backend() const noexcept { return backend_; }

  const std::vector<float>& link_spheres() const noexcept { return current_spheres_; }
  const std::vector<float>& nominal_spheres() const noexcept { return nominal_spheres_; }
  const std::vector<float>& reference_spheres() const noexcept { return reference_spheres_; }
  const std::vector<std::uint32_t>& sphere_collision_mask() const noexcept {
    return sphere_collision_mask_;
  }

  std::int32_t attachment_sphere_capacity(const std::string& link_name) const;
  const std::vector<std::int32_t>& link_sphere_slots(const std::string& link_name) const;

  void attach_object(const SphereAttachment& attachment);
  void detach_object(const std::string& link_name = "attached_object");

  void set_link_collision_enabled(const std::string& link_name, bool enabled);
  void set_link_collision_mask(const std::string& link_name, std::uint32_t layers);
  void set_collision_mask(std::uint32_t layers);

  // Direct in-place overwrite helpers used by GraspCollisionScope RAII save/restore.
  void set_raw_spheres_and_masks(
      const std::vector<float>& spheres,
      const std::vector<std::uint32_t>& masks);
  void set_link_spheres_raw(const std::vector<float>& spheres);

  void update_link_inertial(const LinkInertialUpdate& update);
  void update_links_inertial(const LinkInertialUpdates& updates);

 private:
  void sync_spheres_to_backend();

  RobotArtifact artifact_;
  ComputeBackend* backend_ = nullptr;
  std::vector<float> reference_spheres_;               // [num_spheres * 4] immutable export
  std::vector<float> nominal_spheres_;                 // [num_spheres * 4] post-attachment
  std::vector<float> current_spheres_;                 // [num_spheres * 4] live (-100 disabled)
  std::vector<std::uint32_t> sphere_collision_mask_;   // [num_spheres]
  std::set<std::string> disabled_links_;
  std::unordered_map<std::string, std::vector<std::int32_t>> link_slots_;
};

}  // namespace vkrobo
