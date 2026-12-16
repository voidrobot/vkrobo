// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/artifact.h"
#include "vkrobo/scene.h"

#include <cmath>
#include <cstddef>
#include <fstream>
#include <sstream>

namespace vkrobo {
namespace {

bool read_file_text(const std::string& path, std::string& out, std::string& err) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    err = "Failed to open file: " + path;
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  out = oss.str();
  return true;
}

template <typename T>
bool read_binary_tensor(
    const std::string& path,
    std::size_t expected_count,
    std::vector<T>& out,
    std::string& err) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    err = "Failed to open tensor binary: " + path;
    return false;
  }
  const std::streamsize byte_size = ifs.tellg();
  const std::streamsize expected_bytes = static_cast<std::streamsize>(expected_count * sizeof(T));
  if (byte_size != expected_bytes) {
    err = "Tensor byte-size mismatch for " + path + ": expected " +
          std::to_string(expected_bytes) + ", got " + std::to_string(byte_size);
    return false;
  }
  if (byte_size < 0 || (byte_size % static_cast<std::streamsize>(sizeof(T))) != 0) {
    err = "Invalid tensor binary size for " + path;
    return false;
  }
  out.resize(static_cast<std::size_t>(byte_size) / sizeof(T));
  ifs.seekg(0, std::ios::beg);
  if (byte_size > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), byte_size)) {
    err = "Failed to read tensor binary: " + path;
    return false;
  }
  return true;
}

bool extract_json_int(const std::string& json, const std::string& key, std::int32_t& out) {
  const std::string needle = "\"" + key + "\"";
  const std::size_t pos = json.find(needle);
  if (pos == std::string::npos) {
    return false;
  }
  const std::size_t colon = json.find(':', pos + needle.size());
  if (colon == std::string::npos) {
    return false;
  }
  std::size_t cur = colon + 1;
  while (cur < json.size() && (json[cur] == ' ' || json[cur] == '\t' || json[cur] == '\n')) {
    ++cur;
  }
  try {
    out = std::stoi(json.substr(cur));
    return true;
  } catch (...) {
    return false;
  }
}

bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
  const std::string needle = "\"" + key + "\"";
  const std::size_t pos = json.find(needle);
  if (pos == std::string::npos) {
    return false;
  }
  const std::size_t colon = json.find(':', pos + needle.size());
  if (colon == std::string::npos) {
    return false;
  }
  const std::size_t q0 = json.find('"', colon + 1);
  if (q0 == std::string::npos) {
    return false;
  }
  const std::size_t q1 = json.find('"', q0 + 1);
  if (q1 == std::string::npos) {
    return false;
  }
  out = json.substr(q0 + 1, q1 - q0 - 1);
  return true;
}

}  // namespace

bool load_robot_artifact(
    const std::string& artifact_dir,
    RobotArtifact& out,
    std::string& error_out) {
  std::string manifest_text;
  if (!read_file_text(artifact_dir + "/robot_data_manifest.json", manifest_text, error_out)) {
    return false;
  }
  std::string schema_version;
  if (!extract_json_string(manifest_text, "schema_version", schema_version) ||
      schema_version != "vkrobo_artifact_v1") {
    error_out = "Unsupported or missing schema_version (expected vkrobo_artifact_v1)";
    return false;
  }
  extract_json_string(manifest_text, "robot_name", out.robot_name);
  extract_json_string(manifest_text, "base_link", out.base_link);

  if (!extract_json_int(manifest_text, "num_links", out.num_links) ||
      !extract_json_int(manifest_text, "num_dof", out.num_dof) ||
      !extract_json_int(manifest_text, "num_tool_frames", out.num_tool_frames) ||
      !extract_json_int(manifest_text, "num_spheres", out.num_spheres) ||
      !extract_json_int(manifest_text, "num_self_collision_pairs", out.num_self_collision_pairs)) {
    error_out = "Missing required dimension field in robot_data_manifest.json";
    return false;
  }

  if (out.num_links <= 0 || out.num_dof <= 0 || out.num_tool_frames <= 0 ||
      out.num_spheres < 0 || out.num_self_collision_pairs < 0) {
    error_out = "Invalid non-positive or negative robot dimension in robot_data_manifest.json";
    return false;
  }

  const auto L = static_cast<std::size_t>(out.num_links);
  const auto D = static_cast<std::size_t>(out.num_dof);
  const auto T = static_cast<std::size_t>(out.num_tool_frames);
  const auto S = static_cast<std::size_t>(out.num_spheres);
  const auto P = static_cast<std::size_t>(out.num_self_collision_pairs);

  if (!read_binary_tensor(artifact_dir + "/fixed_transforms.bin", L * 12u, out.fixed_transforms, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/joint_map_type.bin", L, out.joint_map_type, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/joint_map.bin", L, out.joint_map, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/link_map.bin", L, out.link_map, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/tool_frame_map.bin", T, out.tool_frame_map, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/joint_offset_map.bin", L * 2u, out.joint_offset_map, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/tool_joint_links_offsets.bin", T * D + 1u, out.tool_joint_links_offsets, error_out)) return false;
  if (out.tool_joint_links_offsets.front() != 0 || out.tool_joint_links_offsets.back() < 0) {
    error_out = "Invalid tool_joint_links_offsets bounds";
    return false;
  }
  const std::size_t nnz = static_cast<std::size_t>(out.tool_joint_links_offsets.back());
  if (!read_binary_tensor(artifact_dir + "/tool_joint_links_data.bin", nnz, out.tool_joint_links_data, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/link_sphere_map.bin", S, out.link_sphere_map, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/link_spheres.bin", S * 4u, out.link_spheres, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/self_collision_pairs.bin", P * 2u, out.self_collision_pairs, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/self_collision_offsets.bin", S, out.self_collision_offsets, error_out)) return false;

  // Index bounds validation to prevent OOB access on CPU and GPU SSBOs
  for (std::size_t l = 1; l < L; ++l) {
    if (out.link_map[l] < 0 || out.link_map[l] >= static_cast<std::int32_t>(l)) {
      error_out = "link_map violates topological parent ordering (0 <= parent < l)";
      return false;
    }
    if (out.joint_map_type[l] != static_cast<std::int32_t>(JointType::kFixed) &&
        (out.joint_map[l] < 0 || out.joint_map[l] >= out.num_dof)) {
      error_out = "joint_map index out of range";
      return false;
    }
  }
  for (std::int32_t tf : out.tool_frame_map) {
    if (tf < 0 || tf >= out.num_links) {
      error_out = "tool_frame_map index out of range";
      return false;
    }
  }
  for (std::int32_t jl : out.tool_joint_links_data) {
    if (jl < 0 || jl >= out.num_links) {
      error_out = "tool_joint_links_data index out of range";
      return false;
    }
  }
  for (std::int32_t ls : out.link_sphere_map) {
    if (ls < 0 || ls >= out.num_links) {
      error_out = "link_sphere_map index out of range";
      return false;
    }
  }
  for (std::int32_t sp : out.self_collision_pairs) {
    if (sp < 0 || sp >= out.num_spheres) {
      error_out = "self_collision_pairs index out of range";
      return false;
    }
  }
  return true;
}

InvPose make_inv_pose_wxyz(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz) noexcept {
  const float qw = quat_wxyz[0];
  const float qx = -quat_wxyz[1];
  const float qy = -quat_wxyz[2];
  const float qz = -quat_wxyz[3];

  // Rotate -position by q_inv = (qw, qx, qy, qz)
  const float vx = -position[0];
  const float vy = -position[1];
  const float vz = -position[2];

  const float tx = 2.0f * (qy * vz - qz * vy);
  const float ty = 2.0f * (qz * vx - qx * vz);
  const float tz = 2.0f * (qx * vy - qy * vx);

  InvPose inv{};
  inv.tx = vx + qw * tx + (qy * tz - qz * ty);
  inv.ty = vy + qw * ty + (qz * tx - qx * tz);
  inv.tz = vz + qw * tz + (qx * ty - qy * tx);
  inv.qw = qw;
  inv.qx = qx;
  inv.qy = qy;
  inv.qz = qz;
  inv.pad = 0.0f;
  return inv;
}

CapsuleObstacle make_capsule_obstacle(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const std::array<float, 3>& base,
    const std::array<float, 3>& tip,
    float radius,
    bool enabled) noexcept {
  CapsuleObstacle cap{};
  cap.inv_pose = make_inv_pose_wxyz(position, quat_wxyz);
  cap.base_x = base[0];
  cap.base_y = base[1];
  cap.base_z = base[2];
  const float dx = tip[0] - base[0];
  const float dy = tip[1] - base[1];
  const float dz = tip[2] - base[2];
  const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
  cap.segment_length = len;
  if (len > 1e-6f) {
    cap.axis_x = dx / len;
    cap.axis_y = dy / len;
    cap.axis_z = dz / len;
  } else {
    cap.axis_x = 0.0f;
    cap.axis_y = 0.0f;
    cap.axis_z = 1.0f;
  }
  cap.radius = radius;
  cap.enabled = enabled ? 1u : 0u;
  return cap;
}

}  // namespace vkrobo
