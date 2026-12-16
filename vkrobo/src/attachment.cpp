// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/attachment.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "vkrobo/compute_backend.h"

namespace vkrobo {

namespace {

constexpr float kDisabledSphereRadius = -100.0f;

std::array<float, 3> transform_point(const Pose& pose, const std::array<float, 3>& p) {
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(pose.position[i]) || !std::isfinite(p[i])) {
      throw std::invalid_argument("SphereAttachment: non-finite position or sphere center");
    }
  }
  double norm_sq = 0.0;
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(pose.quaternion[i])) {
      throw std::invalid_argument("SphereAttachment: non-finite quaternion");
    }
    const double qv = static_cast<double>(pose.quaternion[i]);
    norm_sq += qv * qv;
  }
  if (!(norm_sq > 0.0) || !std::isfinite(norm_sq)) {
    throw std::invalid_argument("SphereAttachment: zero or non-finite quaternion norm");
  }
  const double inv_n = 1.0 / std::sqrt(norm_sq);
  const double qw = static_cast<double>(pose.quaternion[0]) * inv_n;
  const double qx = static_cast<double>(pose.quaternion[1]) * inv_n;
  const double qy = static_cast<double>(pose.quaternion[2]) * inv_n;
  const double qz = static_cast<double>(pose.quaternion[3]) * inv_n;

  const double px = static_cast<double>(p[0]);
  const double py = static_cast<double>(p[1]);
  const double pz = static_cast<double>(p[2]);

  // t = 2 * (v x p)
  const double tx = 2.0 * (qy * pz - qz * py);
  const double ty = 2.0 * (qz * px - qx * pz);
  const double tz = 2.0 * (qx * py - qy * px);

  // p' = pos + p + w * t + (v x t)
  const double rx = px + qw * tx + (qy * tz - qz * ty);
  const double ry = py + qw * ty + (qz * tx - qx * tz);
  const double rz = pz + qw * tz + (qx * ty - qy * tx);

  return {
      static_cast<float>(static_cast<double>(pose.position[0]) + rx),
      static_cast<float>(static_cast<double>(pose.position[1]) + ry),
      static_cast<float>(static_cast<double>(pose.position[2]) + rz),
  };
}

}  // namespace

SharedRobotModel::SharedRobotModel(const RobotArtifact& artifact, ComputeBackend* backend)
    : artifact_(artifact), backend_(backend) {
  const std::size_t S = static_cast<std::size_t>(std::max<std::int32_t>(0, artifact_.num_spheres));
  if (artifact_.link_spheres.size() != S * 4u) {
    throw std::invalid_argument("SharedRobotModel: link_spheres size mismatch");
  }
  if (artifact_.link_sphere_map.size() != S) {
    throw std::invalid_argument("SharedRobotModel: link_sphere_map size mismatch");
  }
  reference_spheres_ = artifact_.link_spheres;
  nominal_spheres_ = artifact_.link_spheres;
  current_spheres_ = artifact_.link_spheres;
  sphere_collision_mask_.assign(S, 0xFFFFFFFFu);

  for (std::size_t s = 0; s < S; ++s) {
    const std::int32_t link_idx = artifact_.link_sphere_map[s];
    if (link_idx >= 0 && static_cast<std::size_t>(link_idx) < artifact_.link_names.size()) {
      link_slots_[artifact_.link_names[static_cast<std::size_t>(link_idx)]].push_back(
          static_cast<std::int32_t>(s));
    }
  }
}

std::int32_t SharedRobotModel::attachment_sphere_capacity(const std::string& link_name) const {
  const auto& slots = link_sphere_slots(link_name);
  return static_cast<std::int32_t>(slots.size());
}

const std::vector<std::int32_t>& SharedRobotModel::link_sphere_slots(
    const std::string& link_name) const {
  if (artifact_.link_names.empty()) {
    throw std::runtime_error("SharedRobotModel: robot artifact has no link metadata");
  }
  const auto it = link_slots_.find(link_name);
  if (it == link_slots_.end() || it->second.empty()) {
    throw std::invalid_argument("SharedRobotModel: link has no collision sphere slots: " + link_name);
  }
  return it->second;
}

void SharedRobotModel::attach_object(const SphereAttachment& attachment) {
  const auto& slots = link_sphere_slots(attachment.link_name);
  if (attachment.spheres.empty() || attachment.spheres.size() > slots.size()) {
    throw std::invalid_argument(
        "SharedRobotModel::attach_object: sphere count out of link slot capacity");
  }

  // Validate all spheres and transform before mutating state (strong exception guarantee).
  std::vector<std::array<float, 4>> transformed(attachment.spheres.size());
  for (std::size_t i = 0; i < attachment.spheres.size(); ++i) {
    const auto& sp = attachment.spheres[i];
    if (!std::isfinite(sp.radius) || !(sp.radius > 0.0f)) {
      throw std::invalid_argument("SharedRobotModel::attach_object: sphere radius must be finite > 0");
    }
    const auto c = transform_point(attachment.object_in_link, sp.center);
    transformed[i] = {c[0], c[1], c[2], sp.radius};
  }

  for (const std::int32_t slot : slots) {
    const std::size_t base = static_cast<std::size_t>(slot) * 4u;
    nominal_spheres_[base + 0u] = 0.0f;
    nominal_spheres_[base + 1u] = 0.0f;
    nominal_spheres_[base + 2u] = 0.0f;
    nominal_spheres_[base + 3u] = kDisabledSphereRadius;
  }
  for (std::size_t i = 0; i < transformed.size(); ++i) {
    const std::size_t base = static_cast<std::size_t>(slots[i]) * 4u;
    nominal_spheres_[base + 0u] = transformed[i][0];
    nominal_spheres_[base + 1u] = transformed[i][1];
    nominal_spheres_[base + 2u] = transformed[i][2];
    nominal_spheres_[base + 3u] = transformed[i][3];
  }
  sync_spheres_to_backend();
}

void SharedRobotModel::detach_object(const std::string& link_name) {
  const auto& slots = link_sphere_slots(link_name);
  for (const std::int32_t slot : slots) {
    const std::size_t base = static_cast<std::size_t>(slot) * 4u;
    for (std::size_t k = 0; k < 4u; ++k) {
      nominal_spheres_[base + k] = reference_spheres_[base + k];
    }
  }
  sync_spheres_to_backend();
}

void SharedRobotModel::set_link_collision_enabled(const std::string& link_name, bool enabled) {
  (void)link_sphere_slots(link_name);
  bool changed = false;
  if (enabled) {
    changed = (disabled_links_.erase(link_name) > 0u);
  } else {
    changed = disabled_links_.insert(link_name).second;
  }
  if (changed) {
    sync_spheres_to_backend();
  }
}

void SharedRobotModel::set_link_collision_mask(const std::string& link_name, std::uint32_t layers) {
  const auto& slots = link_sphere_slots(link_name);
  for (const std::int32_t slot : slots) {
    sphere_collision_mask_[static_cast<std::size_t>(slot)] = layers;
  }
}

void SharedRobotModel::set_collision_mask(std::uint32_t layers) {
  std::fill(sphere_collision_mask_.begin(), sphere_collision_mask_.end(), layers);
}

void SharedRobotModel::set_raw_spheres_and_masks(
    const std::vector<float>& spheres,
    const std::vector<std::uint32_t>& masks) {
  if (spheres.size() != current_spheres_.size() || masks.size() != sphere_collision_mask_.size()) {
    throw std::invalid_argument("SharedRobotModel::set_raw_spheres_and_masks: size mismatch");
  }
  current_spheres_ = spheres;
  artifact_.link_spheres = current_spheres_;
  sphere_collision_mask_ = masks;
  if (backend_ != nullptr) {
    std::string err;
    if (!backend_->update_link_spheres(current_spheres_, err)) {
      throw std::runtime_error(err);
    }
  }
}

void SharedRobotModel::set_link_spheres_raw(const std::vector<float>& spheres) {
  if (spheres.size() != current_spheres_.size()) {
    throw std::invalid_argument("SharedRobotModel::set_link_spheres_raw: size mismatch");
  }
  current_spheres_ = spheres;
  artifact_.link_spheres = current_spheres_;
  if (backend_ != nullptr) {
    std::string err;
    if (!backend_->update_link_spheres(current_spheres_, err)) {
      throw std::runtime_error(err);
    }
  }
}

void SharedRobotModel::update_link_inertial(const LinkInertialUpdate& update) {
  update_links_inertial(LinkInertialUpdates{update});
}

void SharedRobotModel::update_links_inertial(const LinkInertialUpdates& updates) {
  if (updates.empty()) return;
  const std::size_t L = static_cast<std::size_t>(artifact_.num_links);
  if (artifact_.link_masses_com.size() != L * 4u || artifact_.link_inertias.size() != L * 8u) {
    throw std::runtime_error("SharedRobotModel::update_links_inertial: artifact has no dynamics");
  }
  std::vector<float> new_mc = artifact_.link_masses_com;
  std::vector<float> new_in = artifact_.link_inertias;

  for (const auto& u : updates) {
    std::int32_t link_idx = -1;
    for (std::size_t i = 0; i < artifact_.link_names.size(); ++i) {
      if (artifact_.link_names[i] == u.link_name) {
        link_idx = static_cast<std::int32_t>(i);
        break;
      }
    }
    if (link_idx < 0) {
      throw std::invalid_argument("SharedRobotModel: unknown link_name: " + u.link_name);
    }
    const std::size_t li = static_cast<std::size_t>(link_idx);
    if (u.has_mass) {
      if (!std::isfinite(u.mass) || u.mass < 0.0f) {
        throw std::invalid_argument("SharedRobotModel: invalid link mass");
      }
      new_mc[li * 4u + 3u] = u.mass;
    }
    if (u.has_com) {
      for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(u.com[c])) {
          throw std::invalid_argument("SharedRobotModel: non-finite COM");
        }
        new_mc[li * 4u + static_cast<std::size_t>(c)] = u.com[c];
      }
    }
    if (u.has_inertia) {
      for (int c = 0; c < 6; ++c) {
        if (!std::isfinite(u.inertia[c])) {
          throw std::invalid_argument("SharedRobotModel: non-finite inertia");
        }
        new_in[li * 8u + static_cast<std::size_t>(c)] = u.inertia[c];
      }
    }
  }

  artifact_.link_masses_com = new_mc;
  artifact_.link_inertias = new_in;
  artifact_.has_dynamics = true;
  if (backend_ != nullptr) {
    std::string err;
    if (!backend_->update_dynamics_inertial(new_mc, new_in, err)) {
      throw std::runtime_error(err);
    }
  }
}

void SharedRobotModel::sync_spheres_to_backend() {
  current_spheres_ = nominal_spheres_;
  for (const auto& link_name : disabled_links_) {
    const auto it = link_slots_.find(link_name);
    if (it == link_slots_.end()) continue;
    for (const std::int32_t slot : it->second) {
      current_spheres_[static_cast<std::size_t>(slot) * 4u + 3u] = kDisabledSphereRadius;
    }
  }
  artifact_.link_spheres = current_spheres_;
  if (backend_ != nullptr) {
    std::string err;
    if (!backend_->update_link_spheres(current_spheres_, err)) {
      throw std::runtime_error(err);
    }
  }
}

}  // namespace vkrobo
