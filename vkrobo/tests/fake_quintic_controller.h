// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
// Ported 1:1 from cuRobo v0.9.0 cpp_runtime/robot/tests/fake_quintic_controller.h.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace vkrobo_mpc_test {

constexpr int DOF = 7;
using Joints = std::array<float, DOF>;

struct State {
  Joints q{};
  Joints v{};
  Joints a{};
  Joints jerk{};
};

class FakeQuinticController final {
 public:
  static constexpr float HANDOFF_POSITION_TOLERANCE = 0.05f;
  static constexpr float HANDOFF_VELOCITY_TOLERANCE = 0.1f;
  static constexpr float HANDOFF_ACCELERATION_TOLERANCE = 0.2f;

  struct Segment {
    std::array<Joints, 6> c{};
    float dt = 0.0f;

    State evaluate(float time) const {
      const float x = std::clamp(time / dt, 0.0f, 1.0f);
      const float dt2 = dt * dt;
      const float dt3 = dt2 * dt;
      State out;
      for (int j = 0; j < DOF; ++j) {
        const float c0 = c[0][j], c1 = c[1][j], c2 = c[2][j];
        const float c3 = c[3][j], c4 = c[4][j], c5 = c[5][j];
        out.q[j] = c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * c5))));
        out.v[j] = (c1 + x * (2.0f * c2 + x * (3.0f * c3 + x * (4.0f * c4 + x * 5.0f * c5)))) / dt;
        out.a[j] = (2.0f * c2 + x * (6.0f * c3 + x * (12.0f * c4 + x * 20.0f * c5))) / dt2;
        out.jerk[j] = (6.0f * c3 + x * (24.0f * c4 + x * 60.0f * c5)) / dt3;
      }
      return out;
    }
  };

  explicit FakeQuinticController(const Joints& initial) {
    hold_.q = initial;
  }

  static Segment fit(const State& start, const State& end, float dt) {
    Segment seg;
    seg.dt = dt;
    const float dt2 = dt * dt;
    for (int j = 0; j < DOF; ++j) {
      const float c0 = start.q[j];
      const float c1 = start.v[j] * dt;
      const float c2 = 0.5f * start.a[j] * dt2;
      const float p = end.q[j] - c0 - c1 - c2;
      const float v = end.v[j] * dt - c1 - 2.0f * c2;
      const float a = end.a[j] * dt2 - 2.0f * c2;
      seg.c[0][j] = c0;
      seg.c[1][j] = c1;
      seg.c[2][j] = c2;
      seg.c[3][j] = 10.0f * p - 4.0f * v + 0.5f * a;
      seg.c[4][j] = -15.0f * p + 7.0f * v - a;
      seg.c[5][j] = 6.0f * p - 3.0f * v + 0.5f * a;
    }
    return seg;
  }

  State predict(float seconds = 0.0f) const {
    if (segments_.empty()) return hold_;
    const float time = cursor_ + seconds;
    const float dt = segments_.front().dt;
    const int index = static_cast<int>(std::floor(time / dt + 1.0e-5f));
    if (index < 0) return segments_.front().evaluate(0.0f);
    if (static_cast<std::size_t>(index) < segments_.size()) {
      return segments_[static_cast<std::size_t>(index)].evaluate(time - static_cast<float>(index) * dt);
    }
    return hold_;
  }

  void advance(float seconds) { cursor_ += seconds; }
  void seek(float seconds) { cursor_ = seconds; }

  void accept(
      const std::vector<float>& q,
      const std::vector<float>& v,
      const std::vector<float>& a,
      float dt,
      int samples_per_segment = 1) {
    const int steps = static_cast<int>(q.size()) / DOF;
    if (samples_per_segment <= 0 || (steps - 1) % samples_per_segment != 0) {
      throw std::invalid_argument("Invalid quintic segment stride");
    }
    const State start = predict();
    for (int j = 0; j < DOF; ++j) {
      if (std::abs(start.q[j] - q[static_cast<std::size_t>(j)]) > HANDOFF_POSITION_TOLERANCE ||
          std::abs(start.v[j] - v[static_cast<std::size_t>(j)]) > HANDOFF_VELOCITY_TOLERANCE ||
          std::abs(start.a[j] - a[static_cast<std::size_t>(j)]) > HANDOFF_ACCELERATION_TOLERANCE) {
        throw std::runtime_error("Discontinuous quintic handoff");
      }
    }
    std::vector<Segment> next;
    State prev = start;
    const float seg_dt = dt * static_cast<float>(samples_per_segment);
    for (int s = samples_per_segment; s < steps; s += samples_per_segment) {
      State cur;
      for (int j = 0; j < DOF; ++j) {
        cur.q[j] = q[static_cast<std::size_t>(s * DOF + j)];
        cur.v[j] = v[static_cast<std::size_t>(s * DOF + j)];
        cur.a[j] = a[static_cast<std::size_t>(s * DOF + j)];
      }
      next.push_back(fit(prev, cur, seg_dt));
      prev = cur;
    }
    segments_ = std::move(next);
    hold_ = prev;
    hold_.v = {};
    hold_.a = {};
    hold_.jerk = {};
    cursor_ = 0.0f;
    stopping_ = false;
  }

  void decelerate(float duration) {
    if (stopping_) return;
    const State start = predict();
    State stop;
    for (int j = 0; j < DOF; ++j) {
      stop.q[j] = start.q[j] + 0.5f * duration * start.v[j] +
                  (duration * duration / 12.0f) * start.a[j];
    }
    segments_ = {fit(start, stop, duration)};
    hold_ = stop;
    cursor_ = 0.0f;
    stopping_ = true;
  }

  bool stopping() const { return stopping_; }

  float remaining() const {
    float total = 0.0f;
    for (const auto& seg : segments_) total += seg.dt;
    return std::max(total - cursor_, 0.0f);
  }

 private:
  std::vector<Segment> segments_;
  State hold_{};
  float cursor_ = 0.0f;
  bool stopping_ = false;
};

}  // namespace vkrobo_mpc_test
