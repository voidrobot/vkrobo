// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "bindings_common.h"

#include "vkrobo/robot_loader.h"
#include "vkrobo/version.h"

namespace vkrobo_py {

void bind_core(py::module_& m) {
  m.def("version", []() {
    const auto v = vkrobo::library_version();
    return std::to_string(v.major) + "." + std::to_string(v.minor) + "." + std::to_string(v.patch);
  });
  m.def("vulkan_backend_compiled", &vkrobo::vulkan_backend_compiled);
  m.def("default_spirv_dir", []() {
#ifdef VKROBO_DEFAULT_SPIRV_DIR
    return std::string(VKROBO_DEFAULT_SPIRV_DIR);
#else
    return std::string();
#endif
  });

  py::enum_<vkrobo::BackendKind>(m, "BackendKind")
      .value("CPU", vkrobo::BackendKind::kCpu)
      .value("VULKAN", vkrobo::BackendKind::kVulkan);

  py::enum_<vkrobo::SelfCollisionMode>(m, "SelfCollisionMode")
      .value("MAX", vkrobo::SelfCollisionMode::kMax)
      .value("SUM", vkrobo::SelfCollisionMode::kSum)
      .value("PER_SPHERE_MAX", vkrobo::SelfCollisionMode::kPerSphereMax);

  py::class_<vkrobo::RobotArtifact, std::shared_ptr<vkrobo::RobotArtifact>>(m, "RobotArtifact")
      .def(py::init<>())
      .def_readwrite("robot_name", &vkrobo::RobotArtifact::robot_name)
      .def_readwrite("base_link", &vkrobo::RobotArtifact::base_link)
      .def_readonly("num_links", &vkrobo::RobotArtifact::num_links)
      .def_readonly("num_dof", &vkrobo::RobotArtifact::num_dof)
      .def_readonly("num_tool_frames", &vkrobo::RobotArtifact::num_tool_frames)
      .def_readonly("num_spheres", &vkrobo::RobotArtifact::num_spheres)
      .def_readonly("num_self_collision_pairs", &vkrobo::RobotArtifact::num_self_collision_pairs)
      .def_readonly("link_names", &vkrobo::RobotArtifact::link_names)
      .def_readonly("joint_names", &vkrobo::RobotArtifact::joint_names)
      .def_readonly("tool_frames", &vkrobo::RobotArtifact::tool_frames)
      .def_readonly("has_dynamics", &vkrobo::RobotArtifact::has_dynamics)
      .def_property_readonly("default_joint_position", [](const vkrobo::RobotArtifact& a) {
        return vec_to_np(a.default_joint_position, {static_cast<py::ssize_t>(a.default_joint_position.size())});
      })
      .def_property_readonly("joint_position_bounds", [](const vkrobo::RobotArtifact& a) {
        return vec_to_np(a.joint_position_bounds, {2, static_cast<py::ssize_t>(a.num_dof)});
      })
      .def_property_readonly("joint_velocity_bounds", [](const vkrobo::RobotArtifact& a) {
        return vec_to_np(a.joint_velocity_bounds, {2, static_cast<py::ssize_t>(a.num_dof)});
      })
      .def_property_readonly("joint_acceleration_bounds", [](const vkrobo::RobotArtifact& a) {
        if (a.joint_acceleration_bounds.empty()) return py::array_t<float>(std::vector<py::ssize_t>{0, 0});
        return vec_to_np(a.joint_acceleration_bounds, {2, static_cast<py::ssize_t>(a.num_dof)});
      })
      .def_property_readonly("joint_jerk_bounds", [](const vkrobo::RobotArtifact& a) {
        if (a.joint_jerk_bounds.empty()) return py::array_t<float>(std::vector<py::ssize_t>{0, 0});
        return vec_to_np(a.joint_jerk_bounds, {2, static_cast<py::ssize_t>(a.num_dof)});
      })
      .def_property_readonly("joint_effort_bounds", [](const vkrobo::RobotArtifact& a) {
        if (a.joint_effort_bounds.empty()) return py::array_t<float>(std::vector<py::ssize_t>{0, 0});
        return vec_to_np(a.joint_effort_bounds, {2, static_cast<py::ssize_t>(a.num_dof)});
      })
      .def_property_readonly("link_spheres", [](const vkrobo::RobotArtifact& a) {
        return vec_to_np(a.link_spheres, {static_cast<py::ssize_t>(a.num_spheres), 4});
      })
      .def_readonly("link_sphere_map", &vkrobo::RobotArtifact::link_sphere_map)
      .def_property_readonly("link_masses_com", [](const vkrobo::RobotArtifact& a) {
        if (a.link_masses_com.empty()) return py::array_t<float>(std::vector<py::ssize_t>{0, 4});
        return vec_to_np(a.link_masses_com, {static_cast<py::ssize_t>(a.num_links), 4});
      });

  m.def("load_robot_artifact", [](const std::string& artifact_dir) {
    auto out = std::make_shared<vkrobo::RobotArtifact>();
    std::string err;
    if (!vkrobo::load_robot_artifact(artifact_dir, *out, err)) {
      throw std::runtime_error("load_robot_artifact failed: " + err);
    }
    return out;
  });

  m.def("load_robot_dynamics_extension", [](const std::string& dynamics_dir,
                                            std::shared_ptr<vkrobo::RobotArtifact> artifact) {
    if (!artifact) throw std::invalid_argument("artifact is null");
    std::string err;
    if (!vkrobo::load_robot_dynamics_extension(dynamics_dir, *artifact, err)) {
      throw std::runtime_error("load_robot_dynamics_extension failed: " + err);
    }
  });

  py::class_<vkrobo::UrdfLoadOptions>(m, "UrdfLoadOptions")
      .def(py::init<>())
      .def_readwrite("base_link", &vkrobo::UrdfLoadOptions::base_link)
      .def_readwrite("tool_frames", &vkrobo::UrdfLoadOptions::tool_frames)
      .def_readwrite("locked_joints", &vkrobo::UrdfLoadOptions::locked_joints)
      .def_readwrite("xrdf_or_yaml_path", &vkrobo::UrdfLoadOptions::xrdf_or_yaml_path)
      .def_readwrite("default_joint_lower", &vkrobo::UrdfLoadOptions::default_joint_lower)
      .def_readwrite("default_joint_upper", &vkrobo::UrdfLoadOptions::default_joint_upper)
      .def_readwrite("default_velocity_limit", &vkrobo::UrdfLoadOptions::default_velocity_limit)
      .def_readwrite("default_acceleration_limit", &vkrobo::UrdfLoadOptions::default_acceleration_limit)
      .def_readwrite("default_jerk_limit", &vkrobo::UrdfLoadOptions::default_jerk_limit)
      .def_readwrite("default_effort_limit", &vkrobo::UrdfLoadOptions::default_effort_limit)
      .def_readwrite("gravity", &vkrobo::UrdfLoadOptions::gravity)
      .def_readwrite("placeholder_sphere_radius", &vkrobo::UrdfLoadOptions::placeholder_sphere_radius);

  m.def("load_robot_from_urdf", [](const std::string& urdf_path, const vkrobo::UrdfLoadOptions& opts) {
    auto out = std::make_shared<vkrobo::RobotArtifact>();
    std::string err;
    if (!vkrobo::load_robot_from_urdf(urdf_path, opts, *out, err)) {
      throw std::runtime_error("load_robot_from_urdf failed: " + err);
    }
    return out;
  }, py::arg("urdf_path"), py::arg("options") = vkrobo::UrdfLoadOptions{});

  m.def("lock_robot_joints", [](std::shared_ptr<vkrobo::RobotArtifact> src,
                                const std::vector<std::pair<std::int32_t, float>>& locked) {
    if (!src) throw std::invalid_argument("src artifact is null");
    auto dst = std::make_shared<vkrobo::RobotArtifact>();
    std::vector<std::int32_t> active_map;
    std::string err;
    if (!vkrobo::lock_robot_joints(*src, locked, *dst, active_map, err)) {
      throw std::runtime_error("lock_robot_joints failed: " + err);
    }
    return py::make_tuple(dst, active_map);
  });

  m.def("reduce_kinematics_dof", [](std::shared_ptr<vkrobo::RobotArtifact> original,
                                    const std::vector<std::int32_t>& desired_tools,
                                    bool remove_spheres) {
    if (!original) throw std::invalid_argument("original artifact is null");
    vkrobo::ReducedKinematics red;
    std::string err;
    if (!vkrobo::KinematicsReducer::reduce_dof(*original, desired_tools, remove_spheres, red, err)) {
      throw std::runtime_error("reduce_dof failed: " + err);
    }
    py::dict d;
    d["artifact"] = std::make_shared<vkrobo::RobotArtifact>(std::move(red.artifact));
    d["active_to_src_dof"] = red.active_to_src_dof;
    d["locked_src_dofs"] = red.locked_src_dofs;
    d["locked_values"] = red.locked_values;
    d["original_num_dof"] = red.original_num_dof;
    return d;
  }, py::arg("original"), py::arg("desired_tool_frame_indices"), py::arg("remove_collision_spheres") = false);

  // SceneRuntime
  py::class_<vkrobo::SceneConfig>(m, "SceneConfig")
      .def(py::init<>())
      .def_readwrite("max_cuboids", &vkrobo::SceneConfig::max_cuboids)
      .def_readwrite("max_capsules", &vkrobo::SceneConfig::max_capsules)
      .def_readwrite("max_cylinders", &vkrobo::SceneConfig::max_cylinders)
      .def_readwrite("max_voxel_grids", &vkrobo::SceneConfig::max_voxel_grids)
      .def_readwrite("max_meshes", &vkrobo::SceneConfig::max_meshes)
      .def_readwrite("max_esdf_distance", &vkrobo::SceneConfig::max_esdf_distance);

  py::class_<vkrobo::ObstacleHandle>(m, "ObstacleHandle")
      .def(py::init<>())
      .def_readonly("index", &vkrobo::ObstacleHandle::index)
      .def_readonly("valid", &vkrobo::ObstacleHandle::valid);

  py::class_<vkrobo::SceneRuntime, std::shared_ptr<vkrobo::SceneRuntime>>(m, "SceneRuntime")
      .def(py::init<const vkrobo::SceneConfig&>(), py::arg("config") = vkrobo::SceneConfig{})
      .def("add_cuboid", &vkrobo::SceneRuntime::add_cuboid,
           py::arg("position"), py::arg("quat_wxyz"), py::arg("full_extents"), py::arg("layer_mask") = 1u)
      .def("add_sphere", &vkrobo::SceneRuntime::add_sphere,
           py::arg("position"), py::arg("radius"), py::arg("layer_mask") = 1u)
      .def("add_capsule", &vkrobo::SceneRuntime::add_capsule,
           py::arg("position"), py::arg("quat_wxyz"), py::arg("base"), py::arg("tip"),
           py::arg("radius"), py::arg("layer_mask") = 1u)
      .def("add_cylinder", &vkrobo::SceneRuntime::add_cylinder,
           py::arg("position"), py::arg("quat_wxyz"), py::arg("radius"), py::arg("height"),
           py::arg("layer_mask") = 1u)
      .def("add_voxel_grid", [](vkrobo::SceneRuntime& s,
                                const std::array<float, 3>& pos,
                                const std::array<float, 4>& quat,
                                std::int32_t nx, std::int32_t ny, std::int32_t nz,
                                float voxel_size,
                                const ArrayF32& esdf,
                                std::uint32_t layer_mask) {
        return s.add_voxel_grid(pos, quat, nx, ny, nz, voxel_size, to_f32_vec(esdf), layer_mask);
      }, py::arg("position"), py::arg("quat_wxyz"), py::arg("nx"), py::arg("ny"), py::arg("nz"),
         py::arg("voxel_size"), py::arg("esdf_values"), py::arg("layer_mask") = 1u)
      .def("add_mesh", [](vkrobo::SceneRuntime& s,
                          const std::array<float, 3>& pos,
                          const std::array<float, 4>& quat,
                          const ArrayF32& vertices,
                          const ArrayI32& triangles,
                          std::uint32_t layer_mask) {
        return s.add_mesh(pos, quat, to_f32_vec(vertices), to_i32_vec(triangles), layer_mask);
      }, py::arg("position"), py::arg("quat_wxyz"), py::arg("vertices"), py::arg("triangles"),
         py::arg("layer_mask") = 1u)
      .def("update_pose", &vkrobo::SceneRuntime::update_pose)
      .def("set_enabled", &vkrobo::SceneRuntime::set_enabled)
      .def("set_layers", &vkrobo::SceneRuntime::set_layers)
      .def("clear", &vkrobo::SceneRuntime::clear)
      .def_property_readonly("id", &vkrobo::SceneRuntime::id)
      .def_property_readonly("version", &vkrobo::SceneRuntime::version);

  // ComputeBackend wrapper
  py::class_<PyBackend, std::shared_ptr<PyBackend>>(m, "ComputeBackend")
      .def_static("create_cpu", [](std::shared_ptr<vkrobo::RobotArtifact> artifact) {
        if (!artifact) throw std::invalid_argument("artifact is null");
        auto h = std::make_shared<PyBackend>();
        h->artifact = std::move(artifact);
        h->backend = vkrobo::create_cpu_backend(*h->artifact);
        return h;
      })
      .def_static("create_vulkan", [](std::shared_ptr<vkrobo::RobotArtifact> artifact,
                                      const std::string& spirv_dir,
                                      bool enable_validation) {
        if (!artifact) throw std::invalid_argument("artifact is null");
        auto h = std::make_shared<PyBackend>();
        h->artifact = std::move(artifact);
        std::string err;
        auto bk = vkrobo::create_vulkan_backend(*h->artifact, spirv_dir, enable_validation, err);
        if (!bk) {
          throw std::runtime_error("create_vulkan_backend failed: " + err);
        }
        h->backend = std::move(bk);
        return h;
      }, py::arg("artifact"), py::arg("spirv_dir"), py::arg("enable_validation") = false)
      .def_property_readonly("kind", [](const PyBackend& h) {
        if (!h.backend) throw std::runtime_error("backend is null");
        return h.backend->kind();
      })
      .def_property_readonly("device_name", [](const PyBackend& h) {
        if (!h.backend) throw std::runtime_error("backend is null");
        return h.backend->device_name();
      })
      .def_property_readonly("validation_error_count", [](const PyBackend& h) {
        if (!h.backend) throw std::runtime_error("backend is null");
        return h.backend->validation_error_count();
      })
      .def_property_readonly("artifact", [](const PyBackend& h) { return h.artifact; })
      .def("compute_kinematics", [](PyBackend& h, const ArrayF32& q_batch) {
        const auto buf = q_batch.request();
        const int dof = h.artifact->num_dof;
        if (dof <= 0 || buf.size == 0 || (buf.size % dof) != 0) {
          throw std::invalid_argument("q_batch size must be a positive multiple of num_dof");
        }
        const auto batch_size = static_cast<std::int32_t>(buf.size / dof);
        auto q_vec = to_f32_vec(q_batch);
        vkrobo::KinematicsOutput out;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.backend->compute_kinematics(q_vec, batch_size, out, err);
        }
        if (!ok) throw std::runtime_error("compute_kinematics failed: " + err);
        const auto T = static_cast<py::ssize_t>(h.artifact->num_tool_frames);
        const auto S = static_cast<py::ssize_t>(h.artifact->num_spheres);
        const auto L = static_cast<py::ssize_t>(h.artifact->num_links);
        const auto B = static_cast<py::ssize_t>(batch_size);
        py::dict res;
        res["tool_positions"] = vec_to_np(out.tool_positions, {B, T, 3});
        res["tool_quaternions_wxyz"] = vec_to_np(out.tool_quaternions_wxyz, {B, T, 4});
        res["tool_jacobians"] = vec_to_np(out.tool_jacobians, {B, T, 6, static_cast<py::ssize_t>(dof)});
        res["robot_spheres"] = vec_to_np(out.robot_spheres, {B, S, 4});
        res["cumul_transforms"] = vec_to_np(out.cumul_transforms, {B, L, 3, 4});
        return res;
      })
      .def("compute_self_collision", [](PyBackend& h, const ArrayF32& spheres,
                                        float weight,
                                        vkrobo::SelfCollisionMode mode) {
        const int S = h.artifact->num_spheres;
        const auto buf = spheres.request();
        if (S <= 0 || buf.size == 0 || (buf.size % (S * 4)) != 0) {
          throw std::invalid_argument("robot_spheres size mismatch");
        }
        const auto B = static_cast<std::int32_t>(buf.size / (S * 4));
        auto s_vec = to_f32_vec(spheres);
        vkrobo::SelfCollisionOutput out;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.backend->compute_self_collision(s_vec, B, weight, mode, out, err);
        }
        if (!ok) throw std::runtime_error("compute_self_collision failed: " + err);
        py::dict res;
        res["distances"] = vec_to_np(out.distances, {static_cast<py::ssize_t>(out.distances.size())});
        res["sphere_gradients"] = vec_to_np(out.sphere_gradients, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(S), 4});
        return res;
      }, py::arg("robot_spheres"), py::arg("weight") = 1.0f, py::arg("mode") = vkrobo::SelfCollisionMode::kMax)
      .def("compute_scene_collision", [](PyBackend& h, const ArrayF32& spheres,
                                         std::shared_ptr<vkrobo::SceneRuntime> scene,
                                         float weight,
                                         float activation_distance,
                                         bool sum_distance) {
        if (!scene) throw std::invalid_argument("scene is null");
        const int S = h.artifact->num_spheres;
        const auto buf = spheres.request();
        if (S <= 0 || buf.size == 0 || (buf.size % (S * 4)) != 0) {
          throw std::invalid_argument("robot_spheres size mismatch");
        }
        const auto B = static_cast<std::int32_t>(buf.size / (S * 4));
        auto s_vec = to_f32_vec(spheres);
        vkrobo::SceneCollisionOptions opts;
        opts.sum_distance = sum_distance;
        vkrobo::SceneCollisionOutput out;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.backend->compute_scene_collision(s_vec, B, *scene, weight, activation_distance, opts, out, err);
        }
        if (!ok) throw std::runtime_error("compute_scene_collision failed: " + err);
        py::dict res;
        if (sum_distance) {
          res["distances"] = vec_to_np(out.distances, {static_cast<py::ssize_t>(B)});
        } else {
          res["distances"] = vec_to_np(out.distances, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(S)});
        }
        res["sphere_gradients"] = vec_to_np(out.sphere_gradients, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(S), 4});
        return res;
      }, py::arg("robot_spheres"), py::arg("scene"), py::arg("weight") = 1.0f,
         py::arg("activation_distance") = 0.0f, py::arg("sum_distance") = false)
      .def("compute_rnea_forward", [](PyBackend& h, const ArrayF32& q, const ArrayF32& qd, const ArrayF32& qdd,
                                      bool save_for_backward) {
        if (!h.artifact || !h.backend) throw std::runtime_error("backend/artifact is null");
        const int D = h.artifact->num_dof;
        const auto q_sz = q.request().size;
        if (D <= 0 || q_sz <= 0 || (q_sz % D) != 0) {
          throw std::invalid_argument("compute_rnea_forward: q size must be a positive multiple of num_dof");
        }
        if (qd.request().size != q_sz || qdd.request().size != q_sz) {
          throw std::invalid_argument("compute_rnea_forward: q, qd, qdd must have matching sizes");
        }
        const auto B = static_cast<std::int32_t>(q_sz / D);
        auto qv = to_f32_vec(q);
        auto qdv = to_f32_vec(qd);
        auto qddv = to_f32_vec(qdd);
        vkrobo::RneaOutput rnea_out;
        std::vector<float> fwd_cache;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.backend->compute_rnea_forward(
              qv, qdv, qddv, B, save_for_backward, save_for_backward ? &fwd_cache : nullptr, rnea_out, err);
        }
        if (!ok) throw std::runtime_error("compute_rnea_forward failed: " + err);
        if (save_for_backward) {
          return py::object(py::make_tuple(
              vec_to_np(rnea_out.tau, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)}),
              vec_to_np(fwd_cache, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(h.artifact->num_links), 20})));
        }
        return py::object(vec_to_np(rnea_out.tau, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)}));
      }, py::arg("q"), py::arg("qd"), py::arg("qdd"), py::arg("save_for_backward") = false)
      .def("compute_rnea_backward", [](PyBackend& h, const ArrayF32& q, const ArrayF32& qd,
                                       const ArrayF32& forward_cache, const ArrayF32& grad_tau) {
        if (!h.artifact || !h.backend) throw std::runtime_error("backend/artifact is null");
        const int D = h.artifact->num_dof;
        const int L = h.artifact->num_links;
        const auto q_sz = q.request().size;
        if (D <= 0 || L <= 0 || q_sz <= 0 || (q_sz % D) != 0) {
          throw std::invalid_argument("compute_rnea_backward: invalid q size");
        }
        const auto B = static_cast<std::int32_t>(q_sz / D);
        if (qd.request().size != q_sz || grad_tau.request().size != q_sz ||
            forward_cache.request().size != static_cast<py::ssize_t>(B) * L * 20) {
          throw std::invalid_argument("compute_rnea_backward: input size mismatch");
        }
        auto qv = to_f32_vec(q);
        auto qdv = to_f32_vec(qd);
        auto fcv = to_f32_vec(forward_cache);
        auto gtv = to_f32_vec(grad_tau);
        std::vector<float> gq, gqd, gqdd;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.backend->compute_rnea_backward(qv, qdv, fcv, gtv, B, gq, gqd, gqdd, err);
        }
        if (!ok) throw std::runtime_error("compute_rnea_backward failed: " + err);
        return py::make_tuple(
            vec_to_np(gq, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)}),
            vec_to_np(gqd, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)}),
            vec_to_np(gqdd, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)}));
      })
      .def("compute_crba_forward", [](PyBackend& h, const ArrayF32& q) {
        if (!h.artifact || !h.backend) throw std::runtime_error("backend/artifact is null");
        const int D = h.artifact->num_dof;
        const auto q_sz = q.request().size;
        if (D <= 0 || q_sz <= 0 || (q_sz % D) != 0) {
          throw std::invalid_argument("compute_crba_forward: q size must be a positive multiple of num_dof");
        }
        const auto B = static_cast<std::int32_t>(q_sz / D);
        auto qv = to_f32_vec(q);
        std::vector<float> M;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.backend->compute_crba_forward(qv, B, M, err);
        }
        if (!ok) throw std::runtime_error("compute_crba_forward failed: " + err);
        return vec_to_np(M, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D), static_cast<py::ssize_t>(D)});
      })
      .def("compute_crba_backward", [](PyBackend& h, const ArrayF32& q, const ArrayF32& grad_M) {
        if (!h.artifact || !h.backend) throw std::runtime_error("backend/artifact is null");
        const int D = h.artifact->num_dof;
        const auto q_sz = q.request().size;
        if (D <= 0 || q_sz <= 0 || (q_sz % D) != 0) {
          throw std::invalid_argument("compute_crba_backward: invalid q size");
        }
        const auto B = static_cast<std::int32_t>(q_sz / D);
        if (grad_M.request().size != static_cast<py::ssize_t>(B) * D * D) {
          throw std::invalid_argument("compute_crba_backward: grad_M size mismatch");
        }
        auto qv = to_f32_vec(q);
        auto gmv = to_f32_vec(grad_M);
        std::vector<float> gq;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.backend->compute_crba_backward(qv, gmv, B, gq, err);
        }
        if (!ok) throw std::runtime_error("compute_crba_backward failed: " + err);
        return vec_to_np(gq, {static_cast<py::ssize_t>(B), static_cast<py::ssize_t>(D)});
      })
      .def("compute_filter_depth", [](PyBackend& h, const ArrayF32& depth_in,
                                      const vkrobo::FilterDepthParams& params) {
        const auto buf = depth_in.request();
        if (buf.ndim != 2 && buf.ndim != 3) {
          throw std::invalid_argument("depth_in must be [H,W] or [B,H,W]");
        }
        const std::int32_t B = (buf.ndim == 3) ? static_cast<std::int32_t>(buf.shape[0]) : 1;
        const std::int32_t H = static_cast<std::int32_t>(buf.shape[buf.ndim - 2]);
        const std::int32_t W = static_cast<std::int32_t>(buf.shape[buf.ndim - 1]);
        auto dv = to_f32_vec(depth_in);
        std::vector<float> dout;
        std::vector<std::uint32_t> mask;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.backend->compute_filter_depth(dv, B, H, W, params, dout, mask, err);
        }
        if (!ok) throw std::runtime_error("compute_filter_depth failed: " + err);
        std::vector<py::ssize_t> shape = (buf.ndim == 3)
            ? std::vector<py::ssize_t>{B, H, W}
            : std::vector<py::ssize_t>{H, W};
        py::array_t<bool> mask_b(shape);
        if (mask.size() != static_cast<std::size_t>(mask_b.size())) {
          throw std::runtime_error("compute_filter_depth: internal mask size mismatch");
        }
        auto* md = mask_b.mutable_data();
        for (std::size_t i = 0; i < mask.size(); ++i) md[i] = (mask[i] != 0u);
        return py::make_tuple(vec_to_np(dout, shape), mask_b);
      });
}

}  // namespace vkrobo_py
