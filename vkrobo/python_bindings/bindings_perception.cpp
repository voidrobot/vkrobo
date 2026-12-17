// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "bindings_common.h"

#include "vkrobo/control_utilities.h"
#include "vkrobo/mapper3d.h"
#include "vkrobo/mesh_bvh.h"
#include "vkrobo/pose_calibration.h"
#include "vkrobo/robot_segmenter.h"
#include "vkrobo/sphere_fit.h"

namespace vkrobo_py {

struct PyMapper3D {
  std::shared_ptr<PyBackend> backend;
  std::unique_ptr<vkrobo::Mapper3D> mapper;
};

struct PyPoseCalibration {
  std::shared_ptr<PyBackend> backend;
  std::unique_ptr<vkrobo::PoseCalibration> calib;
};

struct PyRobotSegmenter {
  std::shared_ptr<PyBackend> backend;
  std::unique_ptr<vkrobo::RobotSegmenter> segmenter;
};

void bind_perception(py::module_& m) {
  // --- FilterDepthParams ---
  py::class_<vkrobo::FilterDepthParams>(m, "FilterDepthParams")
      .def(py::init<>())
      .def_readwrite("depth_minimum_distance", &vkrobo::FilterDepthParams::depth_minimum_distance)
      .def_readwrite("depth_maximum_distance", &vkrobo::FilterDepthParams::depth_maximum_distance)
      .def_readwrite("enable_flying_pixel", &vkrobo::FilterDepthParams::enable_flying_pixel)
      .def_readwrite("flying_pixel_threshold", &vkrobo::FilterDepthParams::flying_pixel_threshold)
      .def_readwrite("enable_bilateral", &vkrobo::FilterDepthParams::enable_bilateral)
      .def_readwrite("bilateral_kernel_size", &vkrobo::FilterDepthParams::bilateral_kernel_size)
      .def_readwrite("bilateral_sigma_spatial", &vkrobo::FilterDepthParams::bilateral_sigma_spatial)
      .def_readwrite("bilateral_sigma_depth", &vkrobo::FilterDepthParams::bilateral_sigma_depth);

  // --- Mapper3D ---
  py::class_<vkrobo::Mapper3DConfig>(m, "Mapper3DConfig")
      .def(py::init<>())
      .def_readwrite("voxel_size", &vkrobo::Mapper3DConfig::voxel_size)
      .def_readwrite("truncation_distance", &vkrobo::Mapper3DConfig::truncation_distance)
      .def_readwrite("block_size", &vkrobo::Mapper3DConfig::block_size)
      .def_readwrite("esdf_grid_shape", &vkrobo::Mapper3DConfig::esdf_grid_shape)
      .def_readwrite("esdf_voxel_size", &vkrobo::Mapper3DConfig::esdf_voxel_size)
      .def_readwrite("origin", &vkrobo::Mapper3DConfig::origin)
      .def_readwrite("depth_minimum_distance", &vkrobo::Mapper3DConfig::depth_minimum_distance)
      .def_readwrite("depth_maximum_distance", &vkrobo::Mapper3DConfig::depth_maximum_distance)
      .def_readwrite("minimum_tsdf_weight", &vkrobo::Mapper3DConfig::minimum_tsdf_weight)
      .def_readwrite("feature_dim", &vkrobo::Mapper3DConfig::feature_dim)
      .def_readwrite("enable_instances", &vkrobo::Mapper3DConfig::enable_instances)
      .def_readwrite("enable_rgb", &vkrobo::Mapper3DConfig::enable_rgb);

  py::class_<PyMapper3D, std::shared_ptr<PyMapper3D>>(m, "Mapper3D")
      .def(py::init([](const vkrobo::Mapper3DConfig& cfg, std::shared_ptr<PyBackend> backend) {
        auto h = std::make_shared<PyMapper3D>();
        h->backend = std::move(backend);
        h->mapper = std::make_unique<vkrobo::Mapper3D>(cfg, h->backend ? h->backend->backend.get() : nullptr);
        return h;
      }), py::arg("config") = vkrobo::Mapper3DConfig{}, py::arg("backend") = nullptr)
      .def("reset", [](PyMapper3D& h) { h.mapper->reset(); })
      .def("active_block_count", [](const PyMapper3D& h) { return h.mapper->active_block_count(); })
      .def("integrate_depth", [](PyMapper3D& h, const ArrayF32& depth_hw,
                                 const std::array<float, 4>& intrinsics,
                                 const std::array<float, 3>& cam_pos,
                                 const std::array<float, 4>& cam_quat,
                                 const py::object& rgb_obj,
                                 const py::object& feat_obj,
                                 const py::object& inst_obj) {
        const auto buf = depth_hw.request();
        if (buf.ndim != 2) throw std::invalid_argument("depth_hw must be 2D [H, W]");
        const int H = static_cast<int>(buf.shape[0]);
        const int W = static_cast<int>(buf.shape[1]);
        auto dv = to_f32_vec(depth_hw);
        std::vector<std::uint8_t> rgbv;
        std::vector<float> featv;
        std::vector<std::uint16_t> instv;
        if (!rgb_obj.is_none()) rgbv = to_u8_vec(rgb_obj.cast<ArrayU8>());
        if (!feat_obj.is_none()) featv = to_f32_vec(feat_obj.cast<ArrayF32>());
        if (!inst_obj.is_none()) instv = to_u16_vec(inst_obj.cast<ArrayU16>());
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.mapper->integrate_depth(
              dv, H, W, intrinsics, cam_pos, cam_quat,
              rgbv.empty() ? nullptr : &rgbv,
              featv.empty() ? nullptr : &featv,
              instv.empty() ? nullptr : &instv,
              err);
        }
        if (!ok) throw std::runtime_error("Mapper3D::integrate_depth failed: " + err);
      }, py::arg("depth_hw"), py::arg("intrinsics"), py::arg("cam_pos"), py::arg("cam_quat_wxyz"),
         py::arg("rgb_u8") = py::none(), py::arg("features") = py::none(), py::arg("instance_slots") = py::none())
      .def("integrate_lidar", [](PyMapper3D& h, const ArrayF32& range_hw,
                                 float azim_min, float azim_max, float elev_min, float elev_max,
                                 const std::array<float, 3>& pos, const std::array<float, 4>& quat) {
        const auto buf = range_hw.request();
        if (buf.ndim != 2) throw std::invalid_argument("range_hw must be 2D [H, W]");
        const int H = static_cast<int>(buf.shape[0]);
        const int W = static_cast<int>(buf.shape[1]);
        auto rv = to_f32_vec(range_hw);
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.mapper->integrate_lidar(rv, H, W, azim_min, azim_max, elev_min, elev_max, pos, quat, err);
        }
        if (!ok) throw std::runtime_error("Mapper3D::integrate_lidar failed: " + err);
      })
      .def("decay_and_recycle", [](PyMapper3D& h, float decay, float thresh) {
        h.mapper->decay_and_recycle(decay, thresh);
      }, py::arg("decay_factor") = 0.95f, py::arg("empty_weight_threshold") = 0.05f)
      .def("clear_static_channel", [](PyMapper3D& h) { h.mapper->clear_static_channel(); })
      .def("stamp_cuboid", [](PyMapper3D& h, const std::array<float, 3>& p,
                              const std::array<float, 4>& q, const std::array<float, 3>& ext) {
        h.mapper->stamp_cuboid(p, q, ext);
      })
      .def("stamp_sphere", [](PyMapper3D& h, const std::array<float, 3>& c, float r) {
        h.mapper->stamp_sphere(c, r);
      })
      .def("compute_esdf", [](const PyMapper3D& h) {
        std::vector<float> esdf;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.mapper->compute_esdf(esdf, nullptr, err);
        }
        if (!ok) throw std::runtime_error("Mapper3D::compute_esdf failed: " + err);
        const auto sh = h.mapper->config().esdf_grid_shape;
        return vec_to_np(esdf, {sh[0], sh[1], sh[2]});
      })
      .def("extract_mesh", [](const PyMapper3D& h) {
        vkrobo::ExtractedMesh mesh;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.mapper->extract_mesh(mesh, nullptr, err);
        }
        if (!ok) throw std::runtime_error("Mapper3D::extract_mesh failed: " + err);
        const auto V = static_cast<py::ssize_t>(mesh.vertices.size() / 3);
        const auto F = static_cast<py::ssize_t>(mesh.triangles.size() / 3);
        py::dict d;
        d["vertices"] = vec_to_np(mesh.vertices, {V, 3});
        d["triangles"] = vec_to_np(mesh.triangles, {F, 3});
        d["normals"] = vec_to_np(mesh.normals, {V, 3});
        d["colors"] = vec_to_np(mesh.colors, {V, 3});
        return d;
      })
      .def("render_depth", [](const PyMapper3D& h, int H, int W,
                              const std::array<float, 4>& intr,
                              const std::array<float, 3>& pos,
                              const std::array<float, 4>& quat) {
        if (H <= 0 || W <= 0) throw std::invalid_argument("render_depth height and width must be positive");
        vkrobo::RaycastRenderOutput out;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.mapper->render_depth(H, W, intr, pos, quat, out, err);
        }
        if (!ok) throw std::runtime_error("Mapper3D::render_depth failed: " + err);
        py::dict d;
        d["hit_points"] = vec_to_np(out.hit_points, {H, W, 3});
        d["hit_normals"] = vec_to_np(out.hit_normals, {H, W, 3});
        d["hit_depths"] = vec_to_np(out.hit_depths, {H, W});
        d["valid"] = vec_to_np(out.valid, {H, W});
        return d;
      })
      .def("save_checkpoint", [](const PyMapper3D& h, const std::string& path) {
        std::string err;
        if (!h.mapper->save_checkpoint(path, err)) throw std::runtime_error(err);
      })
      .def("load_checkpoint", [](PyMapper3D& h, const std::string& path, float import_weight) {
        std::string err;
        if (!h.mapper->load_checkpoint(path, import_weight, err)) throw std::runtime_error(err);
      }, py::arg("path"), py::arg("import_weight") = -1.0f);

  // --- PoseCalibration ---
  py::class_<vkrobo::PoseCalibrationConfig>(m, "PoseCalibrationConfig")
      .def(py::init<>())
      .def_readwrite("rotation_samples", &vkrobo::PoseCalibrationConfig::rotation_samples)
      .def_readwrite("coarse_iterations", &vkrobo::PoseCalibrationConfig::coarse_iterations)
      .def_readwrite("fine_iterations", &vkrobo::PoseCalibrationConfig::fine_iterations)
      .def_readwrite("refine_surface", &vkrobo::PoseCalibrationConfig::refine_surface)
      .def_readwrite("surface_iterations", &vkrobo::PoseCalibrationConfig::surface_iterations)
      .def_readwrite("random_seed", &vkrobo::PoseCalibrationConfig::random_seed);

  py::class_<PyPoseCalibration, std::shared_ptr<PyPoseCalibration>>(m, "PoseCalibration")
      .def(py::init([](const vkrobo::PoseCalibrationConfig& cfg, std::shared_ptr<PyBackend> backend) {
        auto h = std::make_shared<PyPoseCalibration>();
        h->backend = std::move(backend);
        h->calib = std::make_unique<vkrobo::PoseCalibration>(cfg, h->backend ? h->backend->backend.get() : nullptr);
        return h;
      }), py::arg("config") = vkrobo::PoseCalibrationConfig{}, py::arg("backend") = nullptr)
      .def("detect", [](const PyPoseCalibration& h,
                        const ArrayF32& vertices,
                        const ArrayI32& triangles,
                        const ArrayF32& observed_points,
                        const py::object& seed_mat_obj) {
        auto vv = to_f32_vec(vertices);
        auto tv = to_i32_vec(triangles);
        auto pv = to_f32_vec(observed_points);
        if ((vv.size() % 3) != 0 || (tv.size() % 3) != 0 || (pv.size() % 3) != 0) {
          throw std::invalid_argument("vertices/triangles/observed_points must have 3 columns");
        }
        vkrobo::CalibrationMesh mesh;
        mesh.vertices.resize(vv.size() / 3);
        for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
          mesh.vertices[i] = {vv[3 * i], vv[3 * i + 1], vv[3 * i + 2]};
        }
        mesh.triangles.resize(tv.size() / 3);
        for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
          mesh.triangles[i] = {tv[3 * i], tv[3 * i + 1], tv[3 * i + 2]};
        }
        std::vector<std::array<float, 3>> obs(pv.size() / 3);
        for (std::size_t i = 0; i < obs.size(); ++i) {
          obs[i] = {pv[3 * i], pv[3 * i + 1], pv[3 * i + 2]};
        }
        std::optional<std::array<float, 16>> seed;
        if (!seed_mat_obj.is_none()) {
          auto sv = to_f32_vec(seed_mat_obj.cast<ArrayF32>());
          if (sv.size() != 16) throw std::invalid_argument("seed matrix must have 16 elements");
          std::array<float, 16> arr{};
          std::copy(sv.begin(), sv.end(), arr.begin());
          seed = arr;
        }
        vkrobo::PoseCalibrationResult res;
        {
          py::gil_scoped_release release;
          res = h.calib->detect(mesh, obs, seed);
        }
        py::dict d;
        d["success"] = res.success;
        d["error"] = res.error;
        d["camera_from_base"] = vec_to_np(
            std::vector<float>(res.camera_from_base.begin(), res.camera_from_base.end()), {4, 4});
        d["icp_mean_distance"] = res.icp_mean_distance;
        d["surface_rms"] = res.surface_rms;
        d["valid_ratio"] = res.valid_ratio;
        d["fine_iterations"] = res.fine_iterations;
        d["surface_iterations"] = res.surface_iterations;
        return d;
      }, py::arg("vertices"), py::arg("triangles"), py::arg("observed_points"),
         py::arg("camera_from_base_seed") = py::none());

  // --- RobotSegmenter ---
  py::class_<PyRobotSegmenter, std::shared_ptr<PyRobotSegmenter>>(m, "RobotSegmenter")
      .def(py::init([](std::shared_ptr<PyBackend> backend, float threshold) {
        if (!backend || !backend->artifact || !backend->backend) {
          throw std::invalid_argument("backend/artifact is null");
        }
        auto h = std::make_shared<PyRobotSegmenter>();
        h->backend = std::move(backend);
        h->segmenter = std::make_unique<vkrobo::RobotSegmenter>(
            *h->backend->artifact, *h->backend->backend, threshold);
        return h;
      }), py::arg("backend"), py::arg("distance_threshold") = 0.05f)
      .def("segment_depth_image", [](PyRobotSegmenter& h,
                                     const ArrayF32& depth_hw,
                                     const std::array<float, 4>& intrinsics_fxfycxcy,
                                     float depth_to_meter,
                                     const std::array<float, 3>& cam_pos,
                                     const std::array<float, 4>& cam_quat_wxyz,
                                     const ArrayF32& q) {
        const auto buf = depth_hw.request();
        if (buf.ndim != 2 || buf.shape[0] <= 0 || buf.shape[1] <= 0) {
          throw std::invalid_argument("segment_depth_image requires positive 2D [H, W] depth array");
        }
        vkrobo::DepthCameraObservation obs;
        obs.height = static_cast<std::int32_t>(buf.shape[0]);
        obs.width = static_cast<std::int32_t>(buf.shape[1]);
        obs.intrinsics.fx = intrinsics_fxfycxcy[0];
        obs.intrinsics.fy = intrinsics_fxfycxcy[1];
        obs.intrinsics.cx = intrinsics_fxfycxcy[2];
        obs.intrinsics.cy = intrinsics_fxfycxcy[3];
        obs.intrinsics.depth_to_meter = depth_to_meter;
        obs.camera_position = cam_pos;
        obs.camera_quaternion_wxyz = cam_quat_wxyz;
        obs.depth_image = to_f32_vec(depth_hw);
        auto qv = to_f32_vec(q);
        vkrobo::RobotSegmentationOutput out;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.segmenter->segment_depth_image(obs, qv, out, err);
        }
        if (!ok) throw std::runtime_error(err);
        return py::make_tuple(
            u8_to_np_bool(out.mask, {obs.height, obs.width}),
            vec_to_np(out.filtered_depth, {obs.height, obs.width}));
      })
      .def("segment_point_cloud", [](PyRobotSegmenter& h, const ArrayF32& pts, const ArrayF32& q) {
        auto pv = to_f32_vec(pts);
        auto qv = to_f32_vec(q);
        std::vector<std::uint8_t> mask;
        std::string err;
        bool ok = false;
        {
          py::gil_scoped_release release;
          ok = h.segmenter->segment_point_cloud(pv, qv, mask, err);
        }
        if (!ok) throw std::runtime_error(err);
        return u8_to_np_bool(mask, {static_cast<py::ssize_t>(mask.size())});
      });

  // --- SphereFit & MorphIt ---
  m.def("fit_spheres_to_mesh", [](const ArrayF32& vertices, const ArrayI32& triangles,
                                  std::int32_t num_spheres, float minimum_radius) {
    auto vv = to_f32_vec(vertices);
    auto tv = to_i32_vec(triangles);
    if ((vv.size() % 3) != 0 || (tv.size() % 3) != 0) {
      throw std::invalid_argument("vertices and triangles must have 3 columns");
    }
    vkrobo::Mesh mesh;
    mesh.vertices.resize(vv.size() / 3);
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
      mesh.vertices[i] = {vv[3 * i], vv[3 * i + 1], vv[3 * i + 2]};
    }
    mesh.triangles.resize(tv.size() / 3);
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
      mesh.triangles[i] = {tv[3 * i], tv[3 * i + 1], tv[3 * i + 2]};
    }
    vkrobo::SphereFitConfig cfg;
    cfg.num_spheres = num_spheres;
    cfg.minimum_radius = minimum_radius;
    vkrobo::SphereFitResult res;
    {
      py::gil_scoped_release release;
      res = vkrobo::fit_spheres_to_mesh(mesh, cfg);
    }
    const auto N = static_cast<py::ssize_t>(res.spheres.size());
    std::vector<float> centers(N * 3), radii(N);
    for (py::ssize_t i = 0; i < N; ++i) {
      centers[3 * i] = res.spheres[i].center[0];
      centers[3 * i + 1] = res.spheres[i].center[1];
      centers[3 * i + 2] = res.spheres[i].center[2];
      radii[i] = res.spheres[i].radius;
    }
    py::dict d;
    d["centers"] = vec_to_np(centers, {N, 3});
    d["radii"] = vec_to_np(radii, {N});
    d["voxel_pitch"] = res.voxel_pitch;
    return d;
  }, py::arg("vertices"), py::arg("triangles"), py::arg("num_spheres") = 8, py::arg("minimum_radius") = 0.0f);

  m.def("morphit_sphere_fit", [](const ArrayF32& vertices, const ArrayI32& triangles,
                                 std::uint32_t num_spheres, std::uint32_t iterations,
                                 std::shared_ptr<PyBackend> backend) {
    auto vv = to_f32_vec(vertices);
    auto tv = to_i32_vec(triangles);
    if (vv.empty() || tv.empty() || (vv.size() % 3) != 0 || (tv.size() % 3) != 0) {
      throw std::invalid_argument("morphit_sphere_fit: vertices and triangles must be non-empty 3-column arrays");
    }
    vkrobo::MeshBvh bvh;
    std::string err;
    if (!bvh.build(vv, tv, err)) throw std::runtime_error("MeshBvh::build failed: " + err);
    vkrobo::MorphItConfig cfg;
    cfg.num_spheres = num_spheres;
    cfg.iterations = iterations;
    vkrobo::MorphItResult res;
    {
      py::gil_scoped_release release;
      res = vkrobo::morphit_sphere_fit(bvh, cfg, backend ? backend->backend.get() : nullptr);
    }
    const auto N = static_cast<py::ssize_t>(res.centers.size());
    std::vector<float> centers(N * 3);
    for (py::ssize_t i = 0; i < N; ++i) {
      centers[3 * i] = res.centers[i][0];
      centers[3 * i + 1] = res.centers[i][1];
      centers[3 * i + 2] = res.centers[i][2];
    }
    py::dict d;
    d["centers"] = vec_to_np(centers, {N, 3});
    d["radii"] = vec_to_np(res.radii, {N});
    d["final_loss"] = res.final_loss;
    d["coverage_fraction"] = res.coverage_fraction;
    d["max_protrusion"] = res.max_protrusion;
    return d;
  }, py::arg("vertices"), py::arg("triangles"), py::arg("num_spheres") = 16u,
     py::arg("iterations") = 100u, py::arg("backend") = nullptr);
}

}  // namespace vkrobo_py
