// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

namespace vkrobo {

// Pinned hardware constraints measured on Arduino VENTUNO Q
// (Qualcomm Dragonwing QCS8275, Adreno A623, Mesa Turnip 25.2.8).
// Source of truth: docs/phase0_vulkan_report.md
struct TargetLimits {
  static constexpr std::size_t kMaxComputeSharedMemoryBytes = 32u * 1024u;
  static constexpr std::size_t kMaxStorageBufferRangeBytes = 128u * 1024u * 1024u;
  static constexpr std::uint32_t kMaxComputeWorkGroupInvocations = 2048u;
  static constexpr std::uint32_t kSubgroupSize = 128u;
  static constexpr std::uint32_t kPreferredWorkGroupSizeX = 128u;
  static constexpr std::int32_t kMaxSelfCollisionSpheres = 256;
  static constexpr std::int32_t kMaxKinematicsLinks = 64;
  static constexpr std::int32_t kMaxDynamicsLinks = 32;
  static constexpr std::int32_t kMaxLineSearchProbes = 32;
  static constexpr std::int32_t kMaxLbfgsHistory = 128;
  static constexpr bool kHasShaderAtomicFloat = false;
  static constexpr bool kHas8BitStorage = false;
  static constexpr bool kHas16BitStorage = true;
  static constexpr bool kHasBufferDeviceAddress = true;
  static constexpr bool kHasTimelineSemaphore = true;
};

}  // namespace vkrobo
