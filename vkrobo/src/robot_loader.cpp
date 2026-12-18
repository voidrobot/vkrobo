// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/robot_loader.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace vkrobo {
namespace {

// Rebuild CSR joint->link tables and influence bitmasks from link_map / joint_map / tool_frame_map.
void rebuild_kinematics_tables(RobotArtifact& art) {
  const int L = art.num_links;
  const int D = art.num_dof;
  const int T = art.num_tool_frames;
  art.influence_word_count = std::max(1, (L + 31) / 32);
  art.joint_link_influence_words.assign(static_cast<std::size_t>(L * art.influence_word_count), 0u);

  std::vector<std::vector<std::int32_t>> j_links(static_cast<std::size_t>(D));
  for (int l = 0; l < L; ++l) {
    int cur = l;
    while (cur >= 0 && cur < L) {
      const int ji = art.joint_map[cur];
      const int jt = art.joint_map_type[cur];
      if (jt >= 0 && ji >= 0 && ji < D) {
        auto& vec = j_links[static_cast<std::size_t>(ji)];
        if (std::find(vec.begin(), vec.end(), cur) == vec.end()) {
          vec.push_back(cur);
        }
        art.joint_link_influence_words[static_cast<std::size_t>(cur * art.influence_word_count + (l / 32))] |=
            (1u << static_cast<std::uint32_t>(l % 32));
      }
      const int p = art.link_map[cur];
      if (p < 0 || p == cur) break;
      cur = p;
    }
  }

  art.joint_links_offsets.assign(static_cast<std::size_t>(D + 1), 0);
  art.joint_links_data.clear();
  for (int j = 0; j < D; ++j) {
    art.joint_links_offsets[j] = static_cast<std::int32_t>(art.joint_links_data.size());
    for (std::int32_t l : j_links[static_cast<std::size_t>(j)]) {
      art.joint_links_data.push_back(l);
    }
  }
  art.joint_links_offsets[D] = static_cast<std::int32_t>(art.joint_links_data.size());

  // Tool joint-link CSR: [num_tool_frames * num_dof + 1], storing ancestor links of tool t mapped to dof d.
  art.tool_joint_links_offsets.assign(static_cast<std::size_t>(T * D + 1), 0);
  art.tool_joint_links_data.clear();
  for (int t = 0; t < T; ++t) {
    std::vector<std::vector<std::int32_t>> per_dof(static_cast<std::size_t>(D));
    int cur = art.tool_frame_map[t];
    while (cur >= 0 && cur < L) {
      if (art.joint_map_type[cur] >= 0 && art.joint_map[cur] >= 0 && art.joint_map[cur] < D) {
        per_dof[static_cast<std::size_t>(art.joint_map[cur])].push_back(cur);
      }
      const int p = art.link_map[cur];
      if (p < 0 || p == cur) break;
      cur = p;
    }
    for (int d = 0; d < D; ++d) {
      art.tool_joint_links_offsets[static_cast<std::size_t>(t * D + d)] =
          static_cast<std::int32_t>(art.tool_joint_links_data.size());
      for (std::int32_t l : per_dof[static_cast<std::size_t>(d)]) {
        art.tool_joint_links_data.push_back(l);
      }
    }
  }
  art.tool_joint_links_offsets[static_cast<std::size_t>(T * D)] =
      static_cast<std::int32_t>(art.tool_joint_links_data.size());
}

void fold_joint_into_fixed_transform(float ft[12], std::int32_t j_type, float angle) noexcept {
  if (j_type < 0) return;
  const float Rf[9] = {ft[0], ft[1], ft[2], ft[4], ft[5], ft[6], ft[8], ft[9], ft[10]};
  if (j_type >= 3) {
    const float s = std::sin(angle), c = std::cos(angle);
    float Rj[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const int ax = j_type - 3;
    if (ax == 0) { Rj[4] = c; Rj[5] = -s; Rj[7] = s; Rj[8] = c; }
    else if (ax == 1) { Rj[0] = c; Rj[2] = s; Rj[6] = -s; Rj[8] = c; }
    else { Rj[0] = c; Rj[1] = -s; Rj[3] = s; Rj[4] = c; }
    float R[9];
    for (int r = 0; r < 3; ++r)
      for (int cc = 0; cc < 3; ++cc)
        R[r * 3 + cc] = Rf[r * 3 + 0] * Rj[cc] + Rf[r * 3 + 1] * Rj[3 + cc] + Rf[r * 3 + 2] * Rj[6 + cc];
    ft[0] = R[0]; ft[1] = R[1]; ft[2] = R[2];
    ft[4] = R[3]; ft[5] = R[4]; ft[6] = R[5];
    ft[8] = R[6]; ft[9] = R[7]; ft[10] = R[8];
  } else {
    ft[3]  += Rf[0 * 3 + j_type] * angle;
    ft[7]  += Rf[1 * 3 + j_type] * angle;
    ft[11] += Rf[2 * 3 + j_type] * angle;
  }
}

void rpy_to_rot3(float roll, float pitch, float yaw, float R[9]) noexcept {
  const float cr = std::cos(roll), sr = std::sin(roll);
  const float cp = std::cos(pitch), sp = std::sin(pitch);
  const float cy = std::cos(yaw), sy = std::sin(yaw);
  R[0] = cy * cp; R[1] = cy * sp * sr - sy * cr; R[2] = cy * sp * cr + sy * sr;
  R[3] = sy * cp; R[4] = sy * sp * sr + cy * cr; R[5] = sy * sp * cr - cy * sr;
  R[6] = -sp;     R[7] = cp * sr;                R[8] = cp * cr;
}

std::string extract_attr(const std::string& tag, const std::string& attr) {
  const std::string key = attr + "=\"";
  const std::size_t pos = tag.find(key);
  if (pos == std::string::npos) return {};
  const std::size_t start = pos + key.size();
  const std::size_t end = tag.find('"', start);
  if (end == std::string::npos) return {};
  return tag.substr(start, end - start);
}

std::array<float, 3> parse_vec3(const std::string& s, const std::array<float, 3>& def = {0, 0, 0}) {
  if (s.empty()) return def;
  std::istringstream iss(s);
  std::array<float, 3> out = def;
  iss >> out[0] >> out[1] >> out[2];
  return out;
}

float parse_float(const std::string& s, float def) {
  if (s.empty()) return def;
  try { return std::stof(s); } catch (...) { return def; }
}

}  // namespace

bool lock_robot_joints(
    const RobotArtifact& src,
    const std::vector<std::pair<std::int32_t, float>>& locked_dof_values,
    RobotArtifact& dst,
    std::vector<std::int32_t>& active_to_src_dof,
    std::string& error_out) {
  if (src.num_links <= 0 || src.num_dof <= 0) {
    error_out = "lock_robot_joints: invalid source artifact";
    return false;
  }
  std::unordered_map<std::int32_t, float> lock_map;
  for (const auto& kv : locked_dof_values) {
    if (kv.first < 0 || kv.first >= src.num_dof || !std::isfinite(kv.second)) {
      error_out = "lock_robot_joints: invalid dof index or non-finite locked value";
      return false;
    }
    lock_map[kv.first] = kv.second;
  }

  active_to_src_dof.clear();
  std::vector<std::int32_t> src_to_active(static_cast<std::size_t>(src.num_dof), -1);
  for (std::int32_t d = 0; d < src.num_dof; ++d) {
    if (lock_map.find(d) == lock_map.end()) {
      src_to_active[static_cast<std::size_t>(d)] = static_cast<std::int32_t>(active_to_src_dof.size());
      active_to_src_dof.push_back(d);
    }
  }
  if (active_to_src_dof.empty()) {
    error_out = "lock_robot_joints: cannot lock all DOFs";
    return false;
  }

  dst = src;
  dst.num_dof = static_cast<std::int32_t>(active_to_src_dof.size());
  for (int l = 0; l < dst.num_links; ++l) {
    const std::int32_t ji = dst.joint_map[l];
    const std::int32_t jt = dst.joint_map_type[l];
    if (jt >= 0 && ji >= 0) {
      auto it = lock_map.find(ji);
      if (it != lock_map.end()) {
        const float q_eff = dst.joint_offset_map[l * 2] * it->second + dst.joint_offset_map[l * 2 + 1];
        fold_joint_into_fixed_transform(&dst.fixed_transforms[static_cast<std::size_t>(l) * 12u], jt, q_eff);
        dst.joint_map_type[l] = -1;
        dst.joint_map[l] = -1;
        dst.joint_offset_map[l * 2] = 1.0f;
        dst.joint_offset_map[l * 2 + 1] = 0.0f;
      } else {
        dst.joint_map[l] = src_to_active[static_cast<std::size_t>(ji)];
      }
    }
  }

  auto compact_bounds = [&](const std::vector<float>& in, std::vector<float>& out) {
    if (in.size() != static_cast<std::size_t>(src.num_dof) * 2u) { out.clear(); return; }
    out.resize(static_cast<std::size_t>(dst.num_dof) * 2u);
    for (int d = 0; d < dst.num_dof; ++d) {
      const int sd = active_to_src_dof[d];
      out[d] = in[sd];
      out[dst.num_dof + d] = in[src.num_dof + sd];
    }
  };
  compact_bounds(src.joint_position_bounds, dst.joint_position_bounds);
  compact_bounds(src.joint_velocity_bounds, dst.joint_velocity_bounds);
  compact_bounds(src.joint_acceleration_bounds, dst.joint_acceleration_bounds);
  compact_bounds(src.joint_jerk_bounds, dst.joint_jerk_bounds);
  compact_bounds(src.joint_effort_bounds, dst.joint_effort_bounds);

  dst.default_joint_position.resize(static_cast<std::size_t>(dst.num_dof));
  for (int d = 0; d < dst.num_dof; ++d) {
    const int sd = active_to_src_dof[d];
    dst.default_joint_position[d] = (sd < static_cast<int>(src.default_joint_position.size()))
                                        ? src.default_joint_position[sd]
                                        : 0.0f;
  }

  rebuild_kinematics_tables(dst);
  return true;
}

bool KinematicsReducer::reduce_dof(
    const RobotArtifact& original,
    const std::vector<std::int32_t>& desired_tool_frame_indices,
    bool remove_collision_spheres,
    ReducedKinematics& out,
    std::string& error_out) {
  if (desired_tool_frame_indices.empty()) {
    error_out = "KinematicsReducer::reduce_dof: desired_tool_frame_indices is empty";
    return false;
  }
  std::unordered_set<std::int32_t> needed_dofs;
  std::vector<std::int32_t> new_tool_map;
  for (std::int32_t ti : desired_tool_frame_indices) {
    if (ti < 0 || ti >= original.num_tool_frames) {
      error_out = "KinematicsReducer::reduce_dof: tool frame index out of range";
      return false;
    }
    const std::int32_t link_idx = original.tool_frame_map[ti];
    new_tool_map.push_back(link_idx);
    int cur = link_idx;
    while (cur >= 0 && cur < original.num_links) {
      if (original.joint_map_type[cur] >= 0 && original.joint_map[cur] >= 0) {
        needed_dofs.insert(original.joint_map[cur]);
      }
      const int p = original.link_map[cur];
      if (p < 0 || p == cur) break;
      cur = p;
    }
  }
  if (needed_dofs.empty()) {
    error_out = "KinematicsReducer::reduce_dof: no movable joints affect desired tool frames";
    return false;
  }

  std::vector<std::pair<std::int32_t, float>> lock_list;
  out.locked_src_dofs.clear();
  out.locked_values.clear();
  out.original_num_dof = original.num_dof;
  for (std::int32_t d = 0; d < original.num_dof; ++d) {
    if (needed_dofs.find(d) == needed_dofs.end()) {
      const float def_q = (d < static_cast<std::int32_t>(original.default_joint_position.size()))
                              ? original.default_joint_position[d]
                              : 0.0f;
      lock_list.push_back({d, def_q});
      out.locked_src_dofs.push_back(d);
      out.locked_values.push_back(def_q);
    }
  }

  RobotArtifact pruned = original;
  pruned.num_tool_frames = static_cast<std::int32_t>(new_tool_map.size());
  pruned.tool_frame_map = std::move(new_tool_map);
  if (remove_collision_spheres && pruned.num_spheres > 0) {
    for (int s = 0; s < pruned.num_spheres; ++s) {
      pruned.link_spheres[static_cast<std::size_t>(s) * 4u + 3u] = -100.0f;
    }
  }

  return lock_robot_joints(pruned, lock_list, out.artifact, out.active_to_src_dof, error_out);
}

bool KinematicsReducer::reconstruct_joint_state(
    const ReducedKinematics& reduced,
    const std::vector<float>& reduced_q,
    std::int32_t batch_size,
    std::vector<float>& full_q_out,
    std::string& error_out) {
  const int rD = reduced.artifact.num_dof;
  const int fD = reduced.original_num_dof;
  if (batch_size <= 0 || rD <= 0 || fD <= 0 ||
      reduced_q.size() != static_cast<std::size_t>(batch_size) * rD) {
    error_out = "KinematicsReducer::reconstruct_joint_state: invalid dimensions";
    return false;
  }
  full_q_out.assign(static_cast<std::size_t>(batch_size) * fD, 0.0f);
  for (int b = 0; b < batch_size; ++b) {
    const std::size_t fb = static_cast<std::size_t>(b) * fD;
    const std::size_t rb = static_cast<std::size_t>(b) * rD;
    for (std::size_t i = 0; i < reduced.locked_src_dofs.size(); ++i) {
      full_q_out[fb + static_cast<std::size_t>(reduced.locked_src_dofs[i])] = reduced.locked_values[i];
    }
    for (int d = 0; d < rD; ++d) {
      full_q_out[fb + static_cast<std::size_t>(reduced.active_to_src_dof[d])] = reduced_q[rb + d];
    }
  }
  return true;
}

bool load_robot_from_urdf(
    const std::string& urdf_path,
    const UrdfLoadOptions& options,
    RobotArtifact& out,
    std::string& error_out) {
  if (!std::isfinite(options.default_joint_lower) || !std::isfinite(options.default_joint_upper) ||
      options.default_joint_lower > options.default_joint_upper ||
      !std::isfinite(options.default_velocity_limit) || options.default_velocity_limit <= 0.0f ||
      !std::isfinite(options.default_acceleration_limit) || options.default_acceleration_limit <= 0.0f ||
      !std::isfinite(options.default_jerk_limit) || options.default_jerk_limit <= 0.0f ||
      !std::isfinite(options.default_effort_limit) || options.default_effort_limit <= 0.0f ||
      !std::isfinite(options.placeholder_sphere_radius) || options.placeholder_sphere_radius <= 0.0f) {
    error_out = "load_robot_from_urdf: invalid UrdfLoadOptions fallback limits";
    return false;
  }
  for (float g : options.gravity) {
    if (!std::isfinite(g)) {
      error_out = "load_robot_from_urdf: non-finite gravity in UrdfLoadOptions";
      return false;
    }
  }
  std::ifstream ifs(urdf_path);
  if (!ifs) {
    error_out = "load_robot_from_urdf: failed to open " + urdf_path;
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string xml = ss.str();

  struct ParsedLink {
    std::string name;
    float mass = 0.0f;
    std::array<float, 3> com = {0, 0, 0};
    std::array<float, 6> inertia = {0, 0, 0, 0, 0, 0};  // ixx, iyy, izz, ixy, ixz, iyz
  };
  struct ParsedJoint {
    std::string name;
    std::string type;
    std::string parent;
    std::string child;
    std::array<float, 3> xyz = {0, 0, 0};
    std::array<float, 3> rpy = {0, 0, 0};
    std::array<float, 3> axis = {1, 0, 0};
    float lower = -3.14159265f;
    float upper = 3.14159265f;
    float velocity = 2.0f;
    float effort = 100.0f;
    std::string mimic_joint;
    float mimic_mult = 1.0f;
    float mimic_offset = 0.0f;
  };

  std::unordered_map<std::string, ParsedLink> links;
  std::vector<ParsedJoint> joints;

  // Parse <link ...> ... </link>
  std::size_t pos = 0;
  while ((pos = xml.find("<link ", pos)) != std::string::npos) {
    const std::size_t tag_end = xml.find('>', pos);
    if (tag_end == std::string::npos) break;
    const std::string open_tag = xml.substr(pos, tag_end - pos + 1);
    ParsedLink lk;
    lk.name = extract_attr(open_tag, "name");
    const bool self_close = (open_tag.size() >= 2 && open_tag[open_tag.size() - 2] == '/');
    std::size_t next_pos = tag_end + 1;
    if (!self_close) {
      const std::size_t close_pos = xml.find("</link>", tag_end);
      if (close_pos != std::string::npos) {
        const std::string body = xml.substr(tag_end + 1, close_pos - tag_end - 1);
        const std::size_t in_pos = body.find("<inertial>");
        if (in_pos != std::string::npos) {
          const std::size_t in_end = body.find("</inertial>", in_pos);
          const std::string ib = body.substr(in_pos, (in_end == std::string::npos) ? std::string::npos : (in_end - in_pos));
          const std::size_t op = ib.find("<origin");
          std::array<float, 3> inertial_rpy = {0.0f, 0.0f, 0.0f};
          if (op != std::string::npos) {
            const std::size_t oe = ib.find('>', op);
            if (oe != std::string::npos) {
              const std::string otag = ib.substr(op, oe - op + 1);
              lk.com = parse_vec3(extract_attr(otag, "xyz"));
              inertial_rpy = parse_vec3(extract_attr(otag, "rpy"));
            }
          }
          const std::size_t mp = ib.find("<mass");
          if (mp != std::string::npos) {
            const std::size_t me = ib.find('>', mp);
            if (me != std::string::npos) lk.mass = parse_float(extract_attr(ib.substr(mp, me - mp + 1), "value"), 0.0f);
          }
          std::size_t ip = std::string::npos;
          std::size_t search_p = 0;
          while ((search_p = ib.find("<inertia", search_p)) != std::string::npos) {
            const std::size_t after = search_p + 8;
            if (after < ib.size() &&
                (std::isspace(static_cast<unsigned char>(ib[after])) || ib[after] == '/' || ib[after] == '>')) {
              ip = search_p;
              break;
            }
            search_p = after;
          }
          if (ip != std::string::npos) {
            const std::size_t ie = ib.find('>', ip);
            if (ie != std::string::npos) {
              const std::string itag = ib.substr(ip, ie - ip + 1);
              const float ixx = parse_float(extract_attr(itag, "ixx"), 0.0f);
              const float iyy = parse_float(extract_attr(itag, "iyy"), 0.0f);
              const float izz = parse_float(extract_attr(itag, "izz"), 0.0f);
              const float ixy = parse_float(extract_attr(itag, "ixy"), 0.0f);
              const float ixz = parse_float(extract_attr(itag, "ixz"), 0.0f);
              const float iyz = parse_float(extract_attr(itag, "iyz"), 0.0f);
              if (inertial_rpy[0] != 0.0f || inertial_rpy[1] != 0.0f || inertial_rpy[2] != 0.0f) {
                const float cr = std::cos(inertial_rpy[0]), sr = std::sin(inertial_rpy[0]);
                const float cp = std::cos(inertial_rpy[1]), sp = std::sin(inertial_rpy[1]);
                const float cy = std::cos(inertial_rpy[2]), sy = std::sin(inertial_rpy[2]);
                const float R[3][3] = {
                    {cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
                    {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
                    {-sp, cp * sr, cp * cr},
                };
                const float I0[3][3] = {
                    {ixx, ixy, ixz},
                    {ixy, iyy, iyz},
                    {ixz, iyz, izz},
                };
                float RI[3][3] = {};
                for (int r = 0; r < 3; ++r)
                  for (int c = 0; c < 3; ++c)
                    for (int k = 0; k < 3; ++k) RI[r][c] += R[r][k] * I0[k][c];
                float Ir[3][3] = {};
                for (int r = 0; r < 3; ++r)
                  for (int c = 0; c < 3; ++c)
                    for (int k = 0; k < 3; ++k) Ir[r][c] += RI[r][k] * R[c][k];
                lk.inertia = {Ir[0][0], Ir[1][1], Ir[2][2], Ir[0][1], Ir[0][2], Ir[1][2]};
              } else {
                lk.inertia = {ixx, iyy, izz, ixy, ixz, iyz};
              }
            }
          }
        }
        next_pos = close_pos + 7;
      }
    }
    if (!lk.name.empty()) links[lk.name] = lk;
    pos = next_pos;
  }

  // Parse <joint ...> ... </joint>
  pos = 0;
  while ((pos = xml.find("<joint ", pos)) != std::string::npos) {
    const std::size_t tag_end = xml.find('>', pos);
    if (tag_end == std::string::npos) break;
    const std::size_t close_pos = xml.find("</joint>", tag_end);
    if (close_pos == std::string::npos) break;
    const std::string open_tag = xml.substr(pos, tag_end - pos + 1);
    const std::string body = xml.substr(tag_end + 1, close_pos - tag_end - 1);
    ParsedJoint j;
    j.lower = options.default_joint_lower;
    j.upper = options.default_joint_upper;
    j.velocity = options.default_velocity_limit;
    j.effort = options.default_effort_limit;
    j.name = extract_attr(open_tag, "name");
    j.type = extract_attr(open_tag, "type");
    auto find_tag = [&](const std::string& tname) -> std::string {
      const std::size_t p = body.find("<" + tname);
      if (p == std::string::npos) return {};
      const std::size_t e = body.find('>', p);
      return (e == std::string::npos) ? std::string{} : body.substr(p, e - p + 1);
    };
    j.parent = extract_attr(find_tag("parent"), "link");
    j.child = extract_attr(find_tag("child"), "link");
    const std::string orig = find_tag("origin");
    j.xyz = parse_vec3(extract_attr(orig, "xyz"));
    j.rpy = parse_vec3(extract_attr(orig, "rpy"));
    const std::string ax = find_tag("axis");
    if (!ax.empty()) j.axis = parse_vec3(extract_attr(ax, "xyz"), {1, 0, 0});
    const std::string lim = find_tag("limit");
    if (!lim.empty()) {
      j.lower = parse_float(extract_attr(lim, "lower"), options.default_joint_lower);
      j.upper = parse_float(extract_attr(lim, "upper"), options.default_joint_upper);
      j.velocity = parse_float(extract_attr(lim, "velocity"), options.default_velocity_limit);
      j.effort = parse_float(extract_attr(lim, "effort"), options.default_effort_limit);
    }
    const std::string mim = find_tag("mimic");
    if (!mim.empty()) {
      j.mimic_joint = extract_attr(mim, "joint");
      j.mimic_mult = parse_float(extract_attr(mim, "multiplier"), 1.0f);
      j.mimic_offset = parse_float(extract_attr(mim, "offset"), 0.0f);
    }
    if (!j.name.empty() && !j.parent.empty() && !j.child.empty()) joints.push_back(j);
    pos = close_pos + 8;
  }

  if (links.empty()) {
    error_out = "load_robot_from_urdf: no <link> elements found in " + urdf_path;
    return false;
  }

  // Determine root link
  std::unordered_set<std::string> child_set;
  std::unordered_map<std::string, std::vector<const ParsedJoint*>> children_of;
  for (const auto& j : joints) {
    child_set.insert(j.child);
    children_of[j.parent].push_back(&j);
  }
  std::string root = options.base_link;
  if (root.empty()) {
    for (const auto& kv : links) {
      if (child_set.find(kv.first) == child_set.end()) { root = kv.first; break; }
    }
  }
  if (root.empty() || links.find(root) == links.end()) {
    error_out = "load_robot_from_urdf: could not identify root link";
    return false;
  }

  // BFS topological ordering of links
  std::vector<std::string> ordered_links;
  std::unordered_map<std::string, int> link_to_idx;
  std::unordered_map<std::string, const ParsedJoint*> parent_joint_of;
  ordered_links.push_back(root);
  link_to_idx[root] = 0;
  for (std::size_t q = 0; q < ordered_links.size(); ++q) {
    const std::string cur = ordered_links[q];
    auto it = children_of.find(cur);
    if (it == children_of.end()) continue;
    for (const ParsedJoint* j : it->second) {
      if (link_to_idx.try_emplace(j->child, static_cast<int>(ordered_links.size())).second) {
        ordered_links.push_back(j->child);
        parent_joint_of[j->child] = j;
      }
    }
  }

  std::unordered_map<std::string, float> lock_by_name;
  for (const auto& kv : options.locked_joints) lock_by_name[kv.first] = kv.second;

  // Assign active DOFs
  std::unordered_map<std::string, int> joint_to_dof;
  std::vector<const ParsedJoint*> active_joints;
  for (const std::string& lname : ordered_links) {
    auto it = parent_joint_of.find(lname);
    if (it == parent_joint_of.end()) continue;
    const ParsedJoint* j = it->second;
    const bool movable = (j->type == "revolute" || j->type == "continuous" || j->type == "prismatic");
    if (movable && j->mimic_joint.empty() && lock_by_name.find(j->name) == lock_by_name.end()) {
      joint_to_dof[j->name] = static_cast<int>(active_joints.size());
      active_joints.push_back(j);
    }
  }

  const int L = static_cast<int>(ordered_links.size());
  const int D = static_cast<int>(active_joints.size());
  if (D <= 0) {
    error_out = "load_robot_from_urdf: no active movable joints found";
    return false;
  }

  out = RobotArtifact{};
  out.num_links = L;
  out.num_dof = D;
  out.base_link = ordered_links[0];
  out.link_names = ordered_links;
  out.joint_names.reserve(static_cast<std::size_t>(D));
  for (int d = 0; d < D; ++d) out.joint_names.push_back(active_joints[d]->name);
  out.fixed_transforms.assign(static_cast<std::size_t>(L) * 12u, 0.0f);
  out.joint_map_type.assign(static_cast<std::size_t>(L), -1);
  out.joint_map.assign(static_cast<std::size_t>(L), -1);
  out.link_map.assign(static_cast<std::size_t>(L), -1);
  out.joint_offset_map.assign(static_cast<std::size_t>(L) * 2u, 0.0f);
  out.link_masses_com.assign(static_cast<std::size_t>(L) * 4u, 0.0f);
  out.link_inertias.assign(static_cast<std::size_t>(L) * 8u, 0.0f);
  out.gravity.assign(options.gravity.begin(), options.gravity.end());

  for (int l = 0; l < L; ++l) {
    const std::string& lname = ordered_links[l];
    const ParsedLink& lk = links[lname];
    out.link_masses_com[l * 4 + 0] = lk.com[0];
    out.link_masses_com[l * 4 + 1] = lk.com[1];
    out.link_masses_com[l * 4 + 2] = lk.com[2];
    out.link_masses_com[l * 4 + 3] = lk.mass;
    for (int i = 0; i < 6; ++i) out.link_inertias[l * 8 + i] = lk.inertia[i];
    out.joint_offset_map[l * 2 + 0] = 1.0f;

    float* ft = &out.fixed_transforms[static_cast<std::size_t>(l) * 12u];
    ft[0] = 1.0f; ft[5] = 1.0f; ft[10] = 1.0f;

    auto pit = parent_joint_of.find(lname);
    if (pit == parent_joint_of.end()) {
      out.link_map[l] = 0;
      continue;
    }
    const ParsedJoint* j = pit->second;
    out.link_map[l] = link_to_idx[j->parent];
    float R[9];
    rpy_to_rot3(j->rpy[0], j->rpy[1], j->rpy[2], R);
    ft[0] = R[0]; ft[1] = R[1]; ft[2] = R[2]; ft[3] = j->xyz[0];
    ft[4] = R[3]; ft[5] = R[4]; ft[6] = R[5]; ft[7] = j->xyz[1];
    ft[8] = R[6]; ft[9] = R[7]; ft[10] = R[8]; ft[11] = j->xyz[2];

    const bool is_rev = (j->type == "revolute" || j->type == "continuous");
    const bool is_pris = (j->type == "prismatic");
    if (!is_rev && !is_pris) continue;

    int axis_idx = 2;
    float sign = 1.0f;
    if (std::fabs(j->axis[0]) >= std::fabs(j->axis[1]) && std::fabs(j->axis[0]) >= std::fabs(j->axis[2])) {
      axis_idx = 0; sign = (j->axis[0] < 0.0f) ? -1.0f : 1.0f;
    } else if (std::fabs(j->axis[1]) >= std::fabs(j->axis[2])) {
      axis_idx = 1; sign = (j->axis[1] < 0.0f) ? -1.0f : 1.0f;
    } else {
      axis_idx = 2; sign = (j->axis[2] < 0.0f) ? -1.0f : 1.0f;
    }
    const int j_type = is_rev ? (3 + axis_idx) : axis_idx;

    auto lit = lock_by_name.find(j->name);
    if (lit != lock_by_name.end()) {
      fold_joint_into_fixed_transform(ft, j_type, sign * lit->second);
      continue;
    }
    if (!j->mimic_joint.empty()) {
      auto mit = joint_to_dof.find(j->mimic_joint);
      if (mit != joint_to_dof.end()) {
        out.joint_map_type[l] = j_type;
        out.joint_map[l] = mit->second;
        out.joint_offset_map[l * 2 + 0] = sign * j->mimic_mult;
        out.joint_offset_map[l * 2 + 1] = sign * j->mimic_offset;
      } else {
        auto mlit = lock_by_name.find(j->mimic_joint);
        if (mlit != lock_by_name.end()) {
          fold_joint_into_fixed_transform(
              ft, j_type, sign * (j->mimic_mult * mlit->second + j->mimic_offset));
        }
      }
      continue;
    }
    auto dit = joint_to_dof.find(j->name);
    if (dit != joint_to_dof.end()) {
      out.joint_map_type[l] = j_type;
      out.joint_map[l] = dit->second;
      out.joint_offset_map[l * 2 + 0] = sign;
      out.joint_offset_map[l * 2 + 1] = 0.0f;
    }
  }

  out.joint_position_bounds.resize(static_cast<std::size_t>(D) * 2u);
  out.joint_velocity_bounds.resize(static_cast<std::size_t>(D) * 2u);
  out.joint_acceleration_bounds.resize(static_cast<std::size_t>(D) * 2u);
  out.joint_jerk_bounds.resize(static_cast<std::size_t>(D) * 2u);
  out.joint_effort_bounds.resize(static_cast<std::size_t>(D) * 2u);
  out.default_joint_position.assign(static_cast<std::size_t>(D), 0.0f);
  for (int d = 0; d < D; ++d) {
    const ParsedJoint* j = active_joints[d];
    out.joint_position_bounds[d] = j->lower;
    out.joint_position_bounds[D + d] = j->upper;
    out.joint_velocity_bounds[d] = -j->velocity;
    out.joint_velocity_bounds[D + d] = j->velocity;
    out.joint_acceleration_bounds[d] = -options.default_acceleration_limit;
    out.joint_acceleration_bounds[D + d] = options.default_acceleration_limit;
    out.joint_jerk_bounds[d] = -options.default_jerk_limit;
    out.joint_jerk_bounds[D + d] = options.default_jerk_limit;
    out.joint_effort_bounds[d] = -j->effort;
    out.joint_effort_bounds[D + d] = j->effort;
    out.default_joint_position[d] = 0.5f * (j->lower + j->upper);
  }

  // Tool frames
  if (!options.tool_frames.empty()) {
    for (const std::string& tf : options.tool_frames) {
      auto it = link_to_idx.find(tf);
      if (it == link_to_idx.end()) {
        error_out = "load_robot_from_urdf: tool_frame not found: " + tf;
        return false;
      }
      out.tool_frame_map.push_back(it->second);
      out.tool_frames.push_back(tf);
    }
  } else {
    out.tool_frame_map.push_back(L - 1);
    out.tool_frames.push_back(ordered_links[L - 1]);
  }
  out.num_tool_frames = static_cast<std::int32_t>(out.tool_frame_map.size());

  // Minimal 1-sphere placeholder if no spheres parsed from XRDF/YAML
  out.num_spheres = 1;
  out.link_sphere_map = {out.tool_frame_map[0]};
  out.link_spheres = {0.0f, 0.0f, 0.0f, options.placeholder_sphere_radius};
  out.num_self_collision_pairs = 0;
  out.self_collision_offsets = {0.0f};
  out.self_collision_pairs.clear();

  rebuild_kinematics_tables(out);
  return true;
}

}  // namespace vkrobo
