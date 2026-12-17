// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "vkrobo/artifact.h"
#include "vkrobo/compute_backend.h"
#include "vkrobo/scene.h"

namespace py = pybind11;

namespace vkrobo_py {

using ArrayF32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
using ArrayI32 = py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>;
using ArrayU8 = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using ArrayU16 = py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast>;
using ArrayU32 = py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast>;

inline std::vector<float> to_f32_vec(const ArrayF32& arr) {
  const auto buf = arr.request();
  if (buf.size == 0) return {};
  const auto* ptr = static_cast<const float*>(buf.ptr);
  return std::vector<float>(ptr, ptr + buf.size);
}

inline std::vector<std::int32_t> to_i32_vec(const ArrayI32& arr) {
  const auto buf = arr.request();
  if (buf.size == 0) return {};
  const auto* ptr = static_cast<const std::int32_t*>(buf.ptr);
  return std::vector<std::int32_t>(ptr, ptr + buf.size);
}

inline std::vector<std::uint8_t> to_u8_vec(const ArrayU8& arr) {
  const auto buf = arr.request();
  if (buf.size == 0) return {};
  const auto* ptr = static_cast<const std::uint8_t*>(buf.ptr);
  return std::vector<std::uint8_t>(ptr, ptr + buf.size);
}

inline std::vector<std::uint16_t> to_u16_vec(const ArrayU16& arr) {
  const auto buf = arr.request();
  if (buf.size == 0) return {};
  const auto* ptr = static_cast<const std::uint16_t*>(buf.ptr);
  return std::vector<std::uint16_t>(ptr, ptr + buf.size);
}

inline std::vector<std::uint32_t> to_u32_vec(const ArrayU32& arr) {
  const auto buf = arr.request();
  if (buf.size == 0) return {};
  const auto* ptr = static_cast<const std::uint32_t*>(buf.ptr);
  return std::vector<std::uint32_t>(ptr, ptr + buf.size);
}

template <typename T>
inline py::array_t<T> vec_to_np(const std::vector<T>& v, const std::vector<py::ssize_t>& shape) {
  py::ssize_t expected = 1;
  for (const auto d : shape) {
    if (d < 0) throw std::invalid_argument("negative array shape");
    expected *= d;
  }
  if (static_cast<std::size_t>(expected) != v.size()) {
    throw std::runtime_error("internal buffer size mismatch during numpy conversion");
  }
  py::array_t<T> out(shape);
  if (!v.empty()) {
    std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(T));
  }
  return out;
}

inline py::array_t<bool> u8_to_np_bool(
    const std::vector<std::uint8_t>& v,
    const std::vector<py::ssize_t>& shape) {
  py::ssize_t expected = 1;
  for (const auto d : shape) {
    if (d < 0) throw std::invalid_argument("negative array shape");
    expected *= d;
  }
  if (static_cast<std::size_t>(expected) != v.size()) {
    throw std::runtime_error("internal bool buffer size mismatch");
  }
  py::array_t<bool> out(shape);
  auto* dst = out.mutable_data();
  for (std::size_t i = 0; i < v.size(); ++i) {
    dst[i] = (v[i] != 0u);
  }
  return out;
}

// Shared ownership wrapper preventing dangling references across Python object lifetimes.
struct PyBackend {
  std::shared_ptr<vkrobo::RobotArtifact> artifact;
  std::shared_ptr<vkrobo::ComputeBackend> backend;
};

void bind_core(py::module_& m);
void bind_solvers(py::module_& m);
void bind_perception(py::module_& m);

}  // namespace vkrobo_py
