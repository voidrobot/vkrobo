// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/artifact.h"
#include "vkrobo/scene.h"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace vkrobo {
namespace {

// ---------------------------------------------------------------------------
// Minimal RFC 8259 recursive-descent JSON parser (zero string heuristics)
// ---------------------------------------------------------------------------
struct JsonValue {
  using Object = std::map<std::string, JsonValue>;
  using Array = std::vector<JsonValue>;
  std::variant<std::nullptr_t, bool, double, std::string, Array, Object> data = nullptr;

  bool is_object() const noexcept { return std::holds_alternative<Object>(data); }
  bool is_array() const noexcept { return std::holds_alternative<Array>(data); }
  bool is_string() const noexcept { return std::holds_alternative<std::string>(data); }
  bool is_number() const noexcept { return std::holds_alternative<double>(data); }

  const Object& as_object() const { return std::get<Object>(data); }
  const Array& as_array() const { return std::get<Array>(data); }
  const std::string& as_string() const { return std::get<std::string>(data); }
  double as_number() const { return std::get<double>(data); }

  const JsonValue* find(const std::string& key) const noexcept {
    const auto* obj = std::get_if<Object>(&data);
    if (obj == nullptr) return nullptr;
    const auto it = obj->find(key);
    return (it == obj->end()) ? nullptr : &it->second;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& src) : s_(src) {}

  bool parse(JsonValue& out, std::string& err) {
    skip_ws();
    if (!parse_value(out, err)) return false;
    skip_ws();
    if (pos_ != s_.size()) {
      err = "Trailing characters after JSON root at offset " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
      ++pos_;
    }
  }

  bool parse_value(JsonValue& out, std::string& err) {
    skip_ws();
    if (pos_ >= s_.size()) {
      err = "Unexpected end of JSON";
      return false;
    }
    const char c = s_[pos_];
    if (c == '{') return parse_object(out, err);
    if (c == '[') return parse_array(out, err);
    if (c == '"') {
      std::string str;
      if (!parse_string(str, err)) return false;
      out.data = std::move(str);
      return true;
    }
    if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      out.data = true;
      return true;
    }
    if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      out.data = false;
      return true;
    }
    if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      out.data = nullptr;
      return true;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number(out, err);
    }
    err = std::string("Unexpected JSON token '") + c + "' at offset " + std::to_string(pos_);
    return false;
  }

  bool parse_string(std::string& out, std::string& err) {
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      err = "Expected '\"' at offset " + std::to_string(pos_);
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= s_.size()) {
          err = "Unterminated escape in JSON string";
          return false;
        }
        const char esc = s_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default:
            err = "Unsupported JSON escape sequence";
            return false;
        }
      } else {
        out.push_back(c);
      }
    }
    err = "Unterminated JSON string";
    return false;
  }

  bool parse_number(JsonValue& out, std::string& err) {
    const char* start = s_.c_str() + pos_;
    char* end = nullptr;
    const double val = std::strtod(start, &end);
    if (end == start || !std::isfinite(val)) {
      err = "Invalid JSON number at offset " + std::to_string(pos_);
      return false;
    }
    pos_ = static_cast<std::size_t>(end - s_.c_str());
    out.data = val;
    return true;
  }

  bool parse_array(JsonValue& out, std::string& err) {
    ++pos_;  // skip '['
    JsonValue::Array arr;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      out.data = std::move(arr);
      return true;
    }
    while (pos_ < s_.size()) {
      JsonValue elem;
      if (!parse_value(elem, err)) return false;
      arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        out.data = std::move(arr);
        return true;
      }
      err = "Expected ',' or ']' in JSON array at offset " + std::to_string(pos_);
      return false;
    }
    err = "Unterminated JSON array";
    return false;
  }

  bool parse_object(JsonValue& out, std::string& err) {
    ++pos_;  // skip '{'
    JsonValue::Object obj;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      out.data = std::move(obj);
      return true;
    }
    while (pos_ < s_.size()) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') {
        err = "Expected ':' after JSON object key at offset " + std::to_string(pos_);
        return false;
      }
      ++pos_;
      JsonValue val;
      if (!parse_value(val, err)) return false;
      obj.emplace(std::move(key), std::move(val));
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        out.data = std::move(obj);
        return true;
      }
      err = "Expected ',' or '}' in JSON object at offset " + std::to_string(pos_);
      return false;
    }
    err = "Unterminated JSON object";
    return false;
  }

  const std::string& s_;
  std::size_t pos_ = 0;
};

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
  out.resize(expected_count);
  ifs.seekg(0, std::ios::beg);
  if (byte_size > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), byte_size)) {
    err = "Failed to read tensor binary: " + path;
    return false;
  }
  return true;
}

bool get_req_string(const JsonValue& root, const std::string& key, std::string& out, std::string& err) {
  const JsonValue* v = root.find(key);
  if (v == nullptr || !v->is_string()) {
    err = "Missing or non-string JSON field: " + key;
    return false;
  }
  out = v->as_string();
  return true;
}

bool get_req_int(const JsonValue& root, const std::string& key, std::int32_t& out, std::string& err) {
  const JsonValue* v = root.find(key);
  if (v == nullptr || !v->is_number()) {
    err = "Missing or non-numeric JSON field: " + key;
    return false;
  }
  const double d = v->as_number();
  if (!std::isfinite(d) || std::trunc(d) != d ||
      d < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
      d > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
    err = "JSON field is not a valid 32-bit integer: " + key;
    return false;
  }
  out = static_cast<std::int32_t>(d);
  return true;
}

bool get_string_array(const JsonValue& root, const std::string& key, std::vector<std::string>& out, std::string& err) {
  const JsonValue* v = root.find(key);
  if (v == nullptr || !v->is_array()) {
    err = "Missing or non-array JSON field: " + key;
    return false;
  }
  out.clear();
  for (const auto& elem : v->as_array()) {
    if (!elem.is_string()) {
      err = "Non-string element in JSON array: " + key;
      return false;
    }
    out.push_back(elem.as_string());
  }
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
  JsonValue root;
  JsonParser parser(manifest_text);
  if (!parser.parse(root, error_out) || !root.is_object()) {
    if (error_out.empty()) error_out = "Manifest root must be a JSON object";
    return false;
  }

  std::string schema_version;
  if (!get_req_string(root, "schema_version", schema_version, error_out) ||
      schema_version != "vkrobo_artifact_v1") {
    error_out = "Unsupported or missing schema_version (expected vkrobo_artifact_v1)";
    return false;
  }
  if (!get_req_string(root, "robot_name", out.robot_name, error_out) ||
      !get_req_string(root, "base_link", out.base_link, error_out) ||
      !get_req_int(root, "num_links", out.num_links, error_out) ||
      !get_req_int(root, "num_dof", out.num_dof, error_out) ||
      !get_req_int(root, "num_tool_frames", out.num_tool_frames, error_out) ||
      !get_req_int(root, "num_spheres", out.num_spheres, error_out) ||
      !get_req_int(root, "num_self_collision_pairs", out.num_self_collision_pairs, error_out) ||
      !get_string_array(root, "link_names", out.link_names, error_out) ||
      !get_string_array(root, "joint_names", out.joint_names, error_out) ||
      !get_string_array(root, "tool_frames", out.tool_frames, error_out)) {
    return false;
  }

  if (out.num_links <= 0 || out.num_dof <= 0 || out.num_tool_frames <= 0 ||
      out.num_spheres < 0 || out.num_self_collision_pairs < 0) {
    error_out = "Invalid non-positive or negative robot dimension in robot_data_manifest.json";
    return false;
  }
  if (out.link_names.size() != static_cast<std::size_t>(out.num_links) ||
      out.joint_names.size() != static_cast<std::size_t>(out.num_dof) ||
      out.tool_frames.size() != static_cast<std::size_t>(out.num_tool_frames)) {
    error_out = "Name array size mismatch in robot_data_manifest.json";
    return false;
  }
  out.influence_word_count = (out.num_links + 31) / 32;

  const auto L = static_cast<std::size_t>(out.num_links);
  const auto D = static_cast<std::size_t>(out.num_dof);
  const auto T = static_cast<std::size_t>(out.num_tool_frames);
  const auto S = static_cast<std::size_t>(out.num_spheres);
  const auto P = static_cast<std::size_t>(out.num_self_collision_pairs);
  const auto W = static_cast<std::size_t>(out.influence_word_count);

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
  for (std::size_t i = 0; i + 1u < out.tool_joint_links_offsets.size(); ++i) {
    if (out.tool_joint_links_offsets[i] < 0 ||
        out.tool_joint_links_offsets[i] > out.tool_joint_links_offsets[i + 1u]) {
      error_out = "tool_joint_links_offsets is not monotonically non-decreasing";
      return false;
    }
  }
  const std::size_t nnz = static_cast<std::size_t>(out.tool_joint_links_offsets.back());
  if (!read_binary_tensor(artifact_dir + "/tool_joint_links_data.bin", nnz, out.tool_joint_links_data, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/link_sphere_map.bin", S, out.link_sphere_map, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/link_spheres.bin", S * 4u, out.link_spheres, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/self_collision_pairs.bin", P * 2u, out.self_collision_pairs, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/self_collision_offsets.bin", S, out.self_collision_offsets, error_out)) return false;

  // Backward VJP & solver bounds tensors
  if (!read_binary_tensor(artifact_dir + "/joint_links_offsets.bin", D + 1u, out.joint_links_offsets, error_out)) return false;
  if (out.joint_links_offsets.front() != 0 || out.joint_links_offsets.back() < 0) {
    error_out = "Invalid joint_links_offsets bounds";
    return false;
  }
  for (std::size_t i = 0; i + 1u < out.joint_links_offsets.size(); ++i) {
    if (out.joint_links_offsets[i] < 0 ||
        out.joint_links_offsets[i] > out.joint_links_offsets[i + 1u]) {
      error_out = "joint_links_offsets is not monotonically non-decreasing";
      return false;
    }
  }
  const std::size_t nnz_bwd = static_cast<std::size_t>(out.joint_links_offsets.back());
  if (!read_binary_tensor(artifact_dir + "/joint_links_data.bin", nnz_bwd, out.joint_links_data, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/joint_link_influence_words.bin", L * W, out.joint_link_influence_words, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/joint_position_bounds.bin", 2u * D, out.joint_position_bounds, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/joint_velocity_bounds.bin", 2u * D, out.joint_velocity_bounds, error_out)) return false;
  if (!read_binary_tensor(artifact_dir + "/default_joint_position.bin", D, out.default_joint_position, error_out)) return false;

  for (std::size_t d = 0; d < D; ++d) {
    if (!std::isfinite(out.joint_position_bounds[d]) || !std::isfinite(out.joint_position_bounds[D + d]) ||
        out.joint_position_bounds[d] > out.joint_position_bounds[D + d] ||
        !std::isfinite(out.joint_velocity_bounds[d]) || !std::isfinite(out.joint_velocity_bounds[D + d]) ||
        out.joint_velocity_bounds[d] > out.joint_velocity_bounds[D + d] ||
        !std::isfinite(out.default_joint_position[d])) {
      error_out = "Invalid or non-finite joint bounds / default_joint_position";
      return false;
    }
  }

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
  for (std::int32_t jl : out.joint_links_data) {
    if (jl < 0 || jl >= out.num_links) {
      error_out = "joint_links_data index out of range";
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

// ---------------------------------------------------------------------------
// Scene pose helpers & persistent mutable SceneRuntime
// ---------------------------------------------------------------------------
InvPose make_inv_pose_wxyz(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz) noexcept {
  const float qw = quat_wxyz[0];
  const float qx = -quat_wxyz[1];
  const float qy = -quat_wxyz[2];
  const float qz = -quat_wxyz[3];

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
    bool enabled,
    std::uint32_t layer_mask) noexcept {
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
  cap.layer_mask = layer_mask;
  return cap;
}

namespace {
std::uint64_t next_scene_runtime_id() noexcept {
  static std::atomic<std::uint64_t> counter{1u};
  return counter.fetch_add(1u, std::memory_order_relaxed);
}
}  // namespace

SceneRuntime::SceneRuntime(const SceneConfig& cfg) : cfg_(cfg), id_(next_scene_runtime_id()) {
  data_.cuboids.reserve(cfg_.max_cuboids);
  data_.capsules.reserve(cfg_.max_capsules);
  data_.cylinders.reserve(cfg_.max_cylinders);
  data_.voxel_grids.reserve(cfg_.max_voxel_grids);
  data_.meshes.reserve(cfg_.max_meshes);
}

SceneRuntime::SceneRuntime(const SceneRuntime& other)
    : cfg_(other.cfg_),
      data_(other.data_),
      mesh_local_bounds_(other.mesh_local_bounds_),
      id_(next_scene_runtime_id()),
      version_(1u) {}

SceneRuntime& SceneRuntime::operator=(const SceneRuntime& other) {
  if (this != &other) {
    cfg_ = other.cfg_;
    data_ = other.data_;
    mesh_local_bounds_ = other.mesh_local_bounds_;
    ++version_;
  }
  return *this;
}

SceneRuntime::SceneRuntime(SceneRuntime&& other) noexcept
    : cfg_(other.cfg_),
      data_(std::move(other.data_)),
      mesh_local_bounds_(std::move(other.mesh_local_bounds_)),
      id_(other.id_),
      version_(other.version_) {
  other.id_ = next_scene_runtime_id();
  other.version_ = 1u;
}

SceneRuntime& SceneRuntime::operator=(SceneRuntime&& other) noexcept {
  if (this != &other) {
    cfg_ = other.cfg_;
    data_ = std::move(other.data_);
    mesh_local_bounds_ = std::move(other.mesh_local_bounds_);
    ++version_;
    other.id_ = next_scene_runtime_id();
    other.version_ = 1u;
  }
  return *this;
}

ObstacleHandle SceneRuntime::add_cuboid(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const std::array<float, 3>& full_extents,
    std::uint32_t layer_mask) {
  if (data_.cuboids.size() >= cfg_.max_cuboids) return ObstacleHandle{};
  if (!std::isfinite(full_extents[0]) || !std::isfinite(full_extents[1]) || !std::isfinite(full_extents[2]) ||
      full_extents[0] <= 0.0f || full_extents[1] <= 0.0f || full_extents[2] <= 0.0f) {
    return ObstacleHandle{};
  }
  CuboidObstacle obs{};
  obs.inv_pose = make_inv_pose_wxyz(position, quat_wxyz);
  obs.full_x = full_extents[0];
  obs.full_y = full_extents[1];
  obs.full_z = full_extents[2];
  obs.enabled = 1u;
  obs.layer_mask = layer_mask;
  const std::uint32_t idx = static_cast<std::uint32_t>(data_.cuboids.size());
  data_.cuboids.push_back(obs);
  ++version_;
  return ObstacleHandle{ObstacleKind::kCuboid, idx, true};
}

ObstacleHandle SceneRuntime::add_sphere(
    const std::array<float, 3>& position,
    float radius,
    std::uint32_t layer_mask) {
  return add_capsule(position, {1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, radius, layer_mask);
}

ObstacleHandle SceneRuntime::add_capsule(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const std::array<float, 3>& base,
    const std::array<float, 3>& tip,
    float radius,
    std::uint32_t layer_mask) {
  if (data_.capsules.size() >= cfg_.max_capsules) return ObstacleHandle{};
  if (!std::isfinite(radius) || radius <= 0.0f) return ObstacleHandle{};
  const std::uint32_t idx = static_cast<std::uint32_t>(data_.capsules.size());
  data_.capsules.push_back(make_capsule_obstacle(position, quat_wxyz, base, tip, radius, true, layer_mask));
  ++version_;
  return ObstacleHandle{ObstacleKind::kCapsule, idx, true};
}

ObstacleHandle SceneRuntime::add_cylinder(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    float radius,
    float height,
    std::uint32_t layer_mask) {
  if (data_.cylinders.size() >= cfg_.max_cylinders) return ObstacleHandle{};
  if (!std::isfinite(radius) || !std::isfinite(height) || radius <= 0.0f || height <= 0.0f) {
    return ObstacleHandle{};
  }
  CylinderObstacle obs{};
  obs.inv_pose = make_inv_pose_wxyz(position, quat_wxyz);
  obs.radius = radius;
  obs.height = height;
  obs.enabled = 1u;
  obs.layer_mask = layer_mask;
  const std::uint32_t idx = static_cast<std::uint32_t>(data_.cylinders.size());
  data_.cylinders.push_back(obs);
  ++version_;
  return ObstacleHandle{ObstacleKind::kCylinder, idx, true};
}

ObstacleHandle SceneRuntime::add_voxel_grid(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    std::int32_t nx,
    std::int32_t ny,
    std::int32_t nz,
    float voxel_size,
    const std::vector<float>& esdf_values,
    std::uint32_t layer_mask) {
  if (data_.voxel_grids.size() >= cfg_.max_voxel_grids || nx <= 0 || ny <= 0 || nz <= 0 || !(voxel_size > 0.0f)) {
    return ObstacleHandle{};
  }
  const std::uint64_t expected =
      static_cast<std::uint64_t>(nx) * static_cast<std::uint64_t>(ny) * static_cast<std::uint64_t>(nz);
  if (esdf_values.size() != expected) return ObstacleHandle{};

  VoxelGridHeader hdr{};
  hdr.inv_pose = make_inv_pose_wxyz(position, quat_wxyz);
  hdr.nx = nx;
  hdr.ny = ny;
  hdr.nz = nz;
  hdr.voxel_size = voxel_size;
  hdr.data_offset = static_cast<std::uint32_t>(data_.voxel_esdf_data.size());
  hdr.max_dist = cfg_.max_esdf_distance;
  hdr.enabled = 1u;
  hdr.layer_mask = layer_mask;

  const std::uint32_t idx = static_cast<std::uint32_t>(data_.voxel_grids.size());
  data_.voxel_grids.push_back(hdr);
  data_.voxel_esdf_data.insert(data_.voxel_esdf_data.end(), esdf_values.begin(), esdf_values.end());
  ++version_;
  return ObstacleHandle{ObstacleKind::kVoxelGrid, idx, true};
}

namespace {
void compute_mesh_world_aabb(
    const std::array<float, 6>& local_bounds,
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    MeshObstacleHeader& hdr) noexcept {
  float qw = quat_wxyz[0];
  float qx = quat_wxyz[1];
  float qy = quat_wxyz[2];
  float qz = quat_wxyz[3];
  const float n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  if (n > 1.0e-12f && std::isfinite(n)) {
    qw /= n; qx /= n; qy /= n; qz /= n;
  } else {
    qw = 1.0f; qx = qy = qz = 0.0f;
  }
  const float lc[3] = {
      0.5f * (local_bounds[0] + local_bounds[3]),
      0.5f * (local_bounds[1] + local_bounds[4]),
      0.5f * (local_bounds[2] + local_bounds[5]),
  };
  const float le[3] = {
      0.5f * (local_bounds[3] - local_bounds[0]),
      0.5f * (local_bounds[4] - local_bounds[1]),
      0.5f * (local_bounds[5] - local_bounds[2]),
  };
  // Rotation matrix R from unit quaternion (wxyz).
  const float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
  const float r01 = 2.0f * (qx * qy - qw * qz);
  const float r02 = 2.0f * (qx * qz + qw * qy);
  const float r10 = 2.0f * (qx * qy + qw * qz);
  const float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
  const float r12 = 2.0f * (qy * qz - qw * qx);
  const float r20 = 2.0f * (qx * qz - qw * qy);
  const float r21 = 2.0f * (qy * qz + qw * qx);
  const float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);

  hdr.world_center_x = position[0] + r00 * lc[0] + r01 * lc[1] + r02 * lc[2];
  hdr.world_center_y = position[1] + r10 * lc[0] + r11 * lc[1] + r12 * lc[2];
  hdr.world_center_z = position[2] + r20 * lc[0] + r21 * lc[1] + r22 * lc[2];
  hdr.world_extent_x = std::fabs(r00) * le[0] + std::fabs(r01) * le[1] + std::fabs(r02) * le[2];
  hdr.world_extent_y = std::fabs(r10) * le[0] + std::fabs(r11) * le[1] + std::fabs(r12) * le[2];
  hdr.world_extent_z = std::fabs(r20) * le[0] + std::fabs(r21) * le[1] + std::fabs(r22) * le[2];
}
}  // namespace

ObstacleHandle SceneRuntime::add_mesh(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const std::vector<float>& vertices,
    const std::vector<std::int32_t>& triangles,
    std::uint32_t layer_mask) {
  MeshBvh bvh;
  std::string err;
  if (!bvh.build(vertices, triangles, err)) {
    return ObstacleHandle{};
  }
  return add_mesh(position, quat_wxyz, bvh, layer_mask);
}

ObstacleHandle SceneRuntime::add_mesh(
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz,
    const MeshBvh& bvh,
    std::uint32_t layer_mask) {
  if (data_.meshes.size() >= cfg_.max_meshes || bvh.empty()) {
    return ObstacleHandle{};
  }
  MeshObstacleHeader hdr{};
  hdr.inv_pose = make_inv_pose_wxyz(position, quat_wxyz);
  const auto sz = bvh.bbox_size();
  hdr.bbox_size_x = sz[0];
  hdr.bbox_size_y = sz[1];
  hdr.bbox_size_z = sz[2];
  hdr.max_distance = 0.5f * std::sqrt(sz[0] * sz[0] + sz[1] * sz[1] + sz[2] * sz[2]);
  const std::array<float, 6> lb{
      bvh.bounds_min()[0], bvh.bounds_min()[1], bvh.bounds_min()[2],
      bvh.bounds_max()[0], bvh.bounds_max()[1], bvh.bounds_max()[2],
  };
  compute_mesh_world_aabb(lb, position, quat_wxyz, hdr);
  hdr.bvh_node_offset = static_cast<std::uint32_t>(data_.mesh_bvh_nodes.size());
  hdr.bvh_node_count = bvh.node_count();
  hdr.tri_offset = static_cast<std::uint32_t>(data_.mesh_triangles.size());
  hdr.tri_count = bvh.triangle_count();
  hdr.enabled = 1u;
  hdr.layer_mask = layer_mask;

  const std::uint32_t idx = static_cast<std::uint32_t>(data_.meshes.size());
  data_.meshes.push_back(hdr);
  mesh_local_bounds_.push_back(lb);
  data_.mesh_bvh_nodes.insert(
      data_.mesh_bvh_nodes.end(), bvh.nodes().begin(), bvh.nodes().end());
  data_.mesh_triangles.insert(
      data_.mesh_triangles.end(), bvh.triangles().begin(), bvh.triangles().end());
  data_.mesh_tri_normals.insert(
      data_.mesh_tri_normals.end(), bvh.tri_normals().begin(), bvh.tri_normals().end());
  ++version_;
  return ObstacleHandle{ObstacleKind::kMesh, idx, true};
}

bool SceneRuntime::update_pose(
    const ObstacleHandle& handle,
    const std::array<float, 3>& position,
    const std::array<float, 4>& quat_wxyz) {
  if (!handle.valid) return false;
  const InvPose inv = make_inv_pose_wxyz(position, quat_wxyz);
  switch (handle.kind) {
    case ObstacleKind::kCuboid:
      if (handle.index >= data_.cuboids.size()) return false;
      data_.cuboids[handle.index].inv_pose = inv;
      break;
    case ObstacleKind::kCapsule:
      if (handle.index >= data_.capsules.size()) return false;
      data_.capsules[handle.index].inv_pose = inv;
      break;
    case ObstacleKind::kCylinder:
      if (handle.index >= data_.cylinders.size()) return false;
      data_.cylinders[handle.index].inv_pose = inv;
      break;
    case ObstacleKind::kVoxelGrid:
      if (handle.index >= data_.voxel_grids.size()) return false;
      data_.voxel_grids[handle.index].inv_pose = inv;
      break;
    case ObstacleKind::kMesh:
      if (handle.index >= data_.meshes.size()) return false;
      data_.meshes[handle.index].inv_pose = inv;
      compute_mesh_world_aabb(
          mesh_local_bounds_[handle.index], position, quat_wxyz, data_.meshes[handle.index]);
      break;
  }
  ++version_;
  return true;
}

bool SceneRuntime::set_enabled(const ObstacleHandle& handle, bool enabled) {
  if (!handle.valid) return false;
  const std::uint32_t flag = enabled ? 1u : 0u;
  switch (handle.kind) {
    case ObstacleKind::kCuboid:
      if (handle.index >= data_.cuboids.size()) return false;
      data_.cuboids[handle.index].enabled = flag;
      break;
    case ObstacleKind::kCapsule:
      if (handle.index >= data_.capsules.size()) return false;
      data_.capsules[handle.index].enabled = flag;
      break;
    case ObstacleKind::kCylinder:
      if (handle.index >= data_.cylinders.size()) return false;
      data_.cylinders[handle.index].enabled = flag;
      break;
    case ObstacleKind::kVoxelGrid:
      if (handle.index >= data_.voxel_grids.size()) return false;
      data_.voxel_grids[handle.index].enabled = flag;
      break;
    case ObstacleKind::kMesh:
      if (handle.index >= data_.meshes.size()) return false;
      data_.meshes[handle.index].enabled = flag;
      break;
  }
  ++version_;
  return true;
}

bool SceneRuntime::set_layers(const ObstacleHandle& handle, std::uint32_t layer_mask) {
  if (!handle.valid) return false;
  switch (handle.kind) {
    case ObstacleKind::kCuboid:
      if (handle.index >= data_.cuboids.size()) return false;
      data_.cuboids[handle.index].layer_mask = layer_mask;
      break;
    case ObstacleKind::kCapsule:
      if (handle.index >= data_.capsules.size()) return false;
      data_.capsules[handle.index].layer_mask = layer_mask;
      break;
    case ObstacleKind::kCylinder:
      if (handle.index >= data_.cylinders.size()) return false;
      data_.cylinders[handle.index].layer_mask = layer_mask;
      break;
    case ObstacleKind::kVoxelGrid:
      if (handle.index >= data_.voxel_grids.size()) return false;
      data_.voxel_grids[handle.index].layer_mask = layer_mask;
      break;
    case ObstacleKind::kMesh:
      if (handle.index >= data_.meshes.size()) return false;
      data_.meshes[handle.index].layer_mask = layer_mask;
      break;
  }
  ++version_;
  return true;
}

void SceneRuntime::clear() {
  data_.cuboids.clear();
  data_.capsules.clear();
  data_.cylinders.clear();
  data_.voxel_grids.clear();
  data_.voxel_esdf_data.clear();
  data_.meshes.clear();
  data_.mesh_bvh_nodes.clear();
  data_.mesh_triangles.clear();
  data_.mesh_tri_normals.clear();
  mesh_local_bounds_.clear();
  ++version_;
}

bool load_robot_dynamics_extension(
    const std::string& dynamics_dir,
    RobotArtifact& artifact,
    std::string& error_out) {
  if (artifact.num_dof <= 0 || artifact.num_links <= 0) {
    error_out = "load_robot_dynamics_extension: artifact must be loaded first";
    return false;
  }
  auto read_exact_f32 = [&](const std::string& fname, std::size_t expected_count,
                            std::vector<float>& dst) -> bool {
    const std::string full = dynamics_dir + "/" + fname;
    std::ifstream ifs(full, std::ios::binary | std::ios::ate);
    if (!ifs) {
      error_out = "Failed to open dynamics tensor: " + full;
      return false;
    }
    const std::streamsize sz = ifs.tellg();
    const std::streamsize expected_bytes = static_cast<std::streamsize>(expected_count * sizeof(float));
    if (sz != expected_bytes) {
      error_out = "Byte size mismatch for " + full + ": expected " +
                  std::to_string(expected_bytes) + ", got " + std::to_string(sz);
      return false;
    }
    ifs.seekg(0, std::ios::beg);
    dst.resize(expected_count);
    if (!ifs.read(reinterpret_cast<char*>(dst.data()), expected_bytes)) {
      error_out = "Failed to read dynamics tensor: " + full;
      return false;
    }
    for (float v : dst) {
      if (!std::isfinite(v)) {
        error_out = "Non-finite value in dynamics tensor: " + full;
        return false;
      }
    }
    return true;
  };

  const std::size_t dof2 = static_cast<std::size_t>(artifact.num_dof) * 2u;
  const std::size_t links = static_cast<std::size_t>(artifact.num_links);
  if (!read_exact_f32("joint_acceleration_bounds.bin", dof2, artifact.joint_acceleration_bounds)) return false;
  if (!read_exact_f32("joint_jerk_bounds.bin", dof2, artifact.joint_jerk_bounds)) return false;
  if (!read_exact_f32("joint_effort_bounds.bin", dof2, artifact.joint_effort_bounds)) return false;
  if (!read_exact_f32("link_masses_com.bin", links * 4u, artifact.link_masses_com)) return false;

  // link_inertias can be [num_links, 8] (padded) or [num_links, 6]
  {
    const std::string full = dynamics_dir + "/link_inertias.bin";
    std::ifstream ifs(full, std::ios::binary | std::ios::ate);
    if (!ifs) {
      error_out = "Failed to open dynamics tensor: " + full;
      return false;
    }
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (sz == static_cast<std::streamsize>(links * 8u * sizeof(float))) {
      artifact.link_inertias.resize(links * 8u);
      if (!ifs.read(reinterpret_cast<char*>(artifact.link_inertias.data()), sz)) {
        error_out = "Failed to read link_inertias.bin";
        return false;
      }
    } else if (sz == static_cast<std::streamsize>(links * 6u * sizeof(float))) {
      std::vector<float> raw6(links * 6u);
      if (!ifs.read(reinterpret_cast<char*>(raw6.data()), sz)) {
        error_out = "Failed to read link_inertias.bin";
        return false;
      }
      artifact.link_inertias.assign(links * 8u, 0.0f);
      for (std::size_t k = 0; k < links; ++k) {
        for (std::size_t j = 0; j < 6u; ++j) {
          artifact.link_inertias[k * 8u + j] = raw6[k * 6u + j];
        }
      }
    } else {
      error_out = "Unexpected byte size for link_inertias.bin: " + std::to_string(sz);
      return false;
    }
    for (float v : artifact.link_inertias) {
      if (!std::isfinite(v)) {
        error_out = "Non-finite value in link_inertias.bin";
        return false;
      }
    }
  }

  // gravity can be 3 floats [gx, gy, gz] or 6 floats [0,0,0, -gx,-gy,-gz]
  {
    const std::string full = dynamics_dir + "/gravity.bin";
    std::ifstream ifs(full, std::ios::binary | std::ios::ate);
    if (!ifs) {
      error_out = "Failed to open dynamics tensor: " + full;
      return false;
    }
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (sz == static_cast<std::streamsize>(6u * sizeof(float))) {
      artifact.gravity.resize(6u);
      if (!ifs.read(reinterpret_cast<char*>(artifact.gravity.data()), sz)) {
        error_out = "Failed to read gravity.bin";
        return false;
      }
    } else if (sz == static_cast<std::streamsize>(3u * sizeof(float))) {
      float g3[3] = {0.0f, 0.0f, 0.0f};
      if (!ifs.read(reinterpret_cast<char*>(g3), sz)) {
        error_out = "Failed to read gravity.bin";
        return false;
      }
      // Featherstone RNEA root acceleration a_0 = -g (cuRobo DynamicsCfg stores gravity=[0,0,-9.81],
      // and passes spatial_gravity = [0, 0, 0, -gx, -gy, -gz] to rnea_forward_kernel).
      artifact.gravity = {0.0f, 0.0f, 0.0f, -g3[0], -g3[1], -g3[2]};
    } else {
      error_out = "Unexpected byte size for gravity.bin: " + std::to_string(sz);
      return false;
    }
    for (float v : artifact.gravity) {
      if (!std::isfinite(v)) {
        error_out = "Non-finite value in gravity.bin";
        return false;
      }
    }
  }

  artifact.has_dynamics = true;
  return true;
}

}  // namespace vkrobo
