// SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
// SPDX-License-Identifier: Apache-2.0
#include "vkrobo/compute_backend.h"
#include "vkrobo/target_limits.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#if defined(VKROBO_HAS_VULKAN) && VKROBO_HAS_VULKAN
#include <vulkan/vulkan.h>
#endif

namespace vkrobo {

#if !defined(VKROBO_HAS_VULKAN) || !VKROBO_HAS_VULKAN

std::unique_ptr<ComputeBackend> create_vulkan_backend(
    const RobotArtifact&,
    const std::string&,
    bool,
    std::string& error_out) {
  error_out = "vkrobo was built without Vulkan support (VKROBO_HAS_VULKAN=0)";
  return nullptr;
}

#else

namespace {

struct VkBufferHandle {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
};

struct ComputePipelineHandle {
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
};

struct KinematicsPushConstants {
  std::int32_t batch_size;
  std::int32_t num_links;
  std::int32_t num_dof;
  std::int32_t num_tool_frames;
  std::int32_t num_spheres;
};
static_assert(sizeof(KinematicsPushConstants) == 20u);

struct SelfCollisionPushConstants {
  std::int32_t batch_size;
  std::int32_t num_spheres;
  std::int32_t num_pairs;
  std::uint32_t mode;
  float weight;
};
static_assert(sizeof(SelfCollisionPushConstants) == 20u);

struct SceneCollisionPushConstants {
  std::int32_t total_spheres;
  std::int32_t num_cuboids;
  std::int32_t num_capsules;
  std::int32_t num_cylinders;
  std::int32_t num_voxel_grids;
  float weight;
  float eta;
};
static_assert(sizeof(SceneCollisionPushConstants) == 28u);

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* user_data) {
  if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
    auto* counter = static_cast<std::atomic<std::uint32_t>*>(user_data);
    counter->fetch_add(1u, std::memory_order_relaxed);
    std::fprintf(stderr, "[Vulkan Validation ERROR] %s\n", data->pMessage);
  } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
    std::fprintf(stderr, "[Vulkan Validation WARN] %s\n", data->pMessage);
  }
  return VK_FALSE;
}

bool read_spirv(const std::string& path, std::vector<std::uint32_t>& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    err = "Failed to open SPIR-V shader: " + path;
    return false;
  }
  const std::streamsize byte_size = ifs.tellg();
  if (byte_size <= 0 || (byte_size % 4) != 0) {
    err = "Invalid SPIR-V byte size: " + path;
    return false;
  }
  out.resize(static_cast<std::size_t>(byte_size) / 4u);
  ifs.seekg(0, std::ios::beg);
  if (!ifs.read(reinterpret_cast<char*>(out.data()), byte_size)) {
    err = "Failed to read SPIR-V file: " + path;
    return false;
  }
  return true;
}

int score_device_type(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
      return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return 1;
    default:
      return 0;
  }
}

class VulkanBackend final : public ComputeBackend {
 public:
  explicit VulkanBackend(const RobotArtifact& artifact) : artifact_(artifact) {}

  ~VulkanBackend() override { cleanup(); }

  bool init(const std::string& spirv_dir, bool enable_validation, std::string& err) {
    if (!create_instance(enable_validation, err)) return false;
    if (!select_device_and_queue(err)) return false;
    if (!create_command_and_descriptor_pools(err)) return false;
    if (!upload_static_artifact(err)) return false;
    if (!create_pipeline(spirv_dir + "/kinematics_forward.comp.spv", 16u, sizeof(KinematicsPushConstants), kin_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/self_collision.comp.spv", 5u, sizeof(SelfCollisionPushConstants), sc_pipe_, err)) return false;
    if (!create_pipeline(spirv_dir + "/scene_collision.comp.spv", 8u, sizeof(SceneCollisionPushConstants), scene_pipe_, err)) return false;
    return true;
  }

  BackendKind kind() const noexcept override { return BackendKind::kVulkan; }
  std::string device_name() const override { return device_name_; }
  std::uint32_t validation_error_count() const noexcept override {
    return validation_errors_.load(std::memory_order_relaxed);
  }

  bool compute_kinematics(
      const std::vector<float>& q_batch,
      std::int32_t batch_size,
      KinematicsOutput& out,
      std::string& err) override {
    const int L = artifact_.num_links;
    const int D = artifact_.num_dof;
    const int T = artifact_.num_tool_frames;
    const int S = artifact_.num_spheres;
    if (batch_size <= 0 || static_cast<std::size_t>(batch_size * D) != q_batch.size()) {
      err = "Invalid q_batch size for Vulkan compute_kinematics";
      return false;
    }

    VkBufferHandle q_buf, cumul_buf, pos_buf, quat_buf, jac_buf, sph_buf;
    auto destroy_temps = [&]() {
      destroy_buffer(q_buf);
      destroy_buffer(cumul_buf);
      destroy_buffer(pos_buf);
      destroy_buffer(quat_buf);
      destroy_buffer(jac_buf);
      destroy_buffer(sph_buf);
    };

    if (!create_storage_buffer(q_batch.size() * sizeof(float), q_batch.data(), q_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(batch_size * L * 12) * sizeof(float), nullptr, cumul_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(batch_size * T * 3) * sizeof(float), nullptr, pos_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(batch_size * T * 4) * sizeof(float), nullptr, quat_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(batch_size * T * 6 * D) * sizeof(float), nullptr, jac_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(batch_size * S * 4) * sizeof(float), nullptr, sph_buf, err)) {
      destroy_temps();
      return false;
    }

    const std::vector<VkBufferHandle*> bindings = {
        &buf_fixed_transforms_,
        &buf_joint_map_type_,
        &buf_joint_map_,
        &buf_link_map_,
        &buf_tool_frame_map_,
        &buf_joint_offset_map_,
        &buf_tj_offsets_,
        &buf_tj_data_,
        &buf_link_sphere_map_,
        &buf_link_spheres_,
        &q_buf,
        &cumul_buf,
        &pos_buf,
        &quat_buf,
        &jac_buf,
        &sph_buf,
    };

    const KinematicsPushConstants pc{batch_size, L, D, T, S};
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(batch_size) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;

    if (!dispatch_sync(kin_pipe_, bindings, &pc, sizeof(pc), groups_x, err)) {
      destroy_temps();
      return false;
    }

    out.tool_positions.resize(static_cast<std::size_t>(batch_size * T * 3));
    out.tool_quaternions_wxyz.resize(static_cast<std::size_t>(batch_size * T * 4));
    out.tool_jacobians.resize(static_cast<std::size_t>(batch_size * T * 6 * D));
    out.robot_spheres.resize(static_cast<std::size_t>(batch_size * S * 4));

    std::memcpy(out.tool_positions.data(), pos_buf.mapped, out.tool_positions.size() * sizeof(float));
    std::memcpy(out.tool_quaternions_wxyz.data(), quat_buf.mapped, out.tool_quaternions_wxyz.size() * sizeof(float));
    std::memcpy(out.tool_jacobians.data(), jac_buf.mapped, out.tool_jacobians.size() * sizeof(float));
    std::memcpy(out.robot_spheres.data(), sph_buf.mapped, out.robot_spheres.size() * sizeof(float));

    destroy_temps();
    return true;
  }

  bool compute_self_collision(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      float weight,
      SelfCollisionMode mode,
      SelfCollisionOutput& out,
      std::string& err) override {
    const int S = artifact_.num_spheres;
    const int P = artifact_.num_self_collision_pairs;
    if (S > TargetLimits::kMaxSelfCollisionSpheres) {
      err = "num_spheres exceeds TargetLimits::kMaxSelfCollisionSpheres (256)";
      return false;
    }
    if (batch_size <= 0 ||
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(S) * 4u != robot_spheres.size()) {
      err = "Invalid robot_spheres size for Vulkan compute_self_collision";
      return false;
    }

    VkBufferHandle sph_buf, dist_buf, grad_buf;
    auto destroy_temps = [&]() {
      destroy_buffer(sph_buf);
      destroy_buffer(dist_buf);
      destroy_buffer(grad_buf);
    };

    if (!create_storage_buffer(robot_spheres.size() * sizeof(float), robot_spheres.data(), sph_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(batch_size) * sizeof(float), nullptr, dist_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(batch_size * S * 4) * sizeof(float), nullptr, grad_buf, err)) {
      destroy_temps();
      return false;
    }

    const std::vector<VkBufferHandle*> bindings = {
        &sph_buf,
        &buf_sc_offsets_,
        &buf_sc_pairs_,
        &dist_buf,
        &grad_buf,
    };

    const SelfCollisionPushConstants pc{
        batch_size, S, P, static_cast<std::uint32_t>(mode), weight};
    if (!dispatch_sync(sc_pipe_, bindings, &pc, sizeof(pc), static_cast<std::uint32_t>(batch_size), err)) {
      destroy_temps();
      return false;
    }

    out.distances.resize(static_cast<std::size_t>(batch_size));
    out.sphere_gradients.resize(static_cast<std::size_t>(batch_size * S * 4));
    std::memcpy(out.distances.data(), dist_buf.mapped, out.distances.size() * sizeof(float));
    std::memcpy(out.sphere_gradients.data(), grad_buf.mapped, out.sphere_gradients.size() * sizeof(float));

    destroy_temps();
    return true;
  }

  bool compute_scene_collision(
      const std::vector<float>& robot_spheres,
      std::int32_t batch_size,
      const SceneData& scene,
      float weight,
      float activation_distance,
      SceneCollisionOutput& out,
      std::string& err) override {
    const int S = artifact_.num_spheres;
    if (batch_size <= 0 ||
        static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(S) * 4u != robot_spheres.size()) {
      err = "Invalid robot_spheres size for Vulkan compute_scene_collision";
      return false;
    }
    if (!(activation_distance >= 0.0f)) {
      err = "Invalid activation_distance (must be finite and >= 0)";
      return false;
    }
    for (const auto& hdr : scene.voxel_grids) {
      if (hdr.enabled == 0u) continue;
      if (hdr.nx <= 0 || hdr.ny <= 0 || hdr.nz <= 0 || !(hdr.voxel_size > 0.0f)) {
        err = "Invalid VoxelGridHeader dims or voxel_size";
        return false;
      }
      const std::uint64_t count =
          static_cast<std::uint64_t>(hdr.nx) * static_cast<std::uint64_t>(hdr.ny) * static_cast<std::uint64_t>(hdr.nz);
      if (static_cast<std::uint64_t>(hdr.data_offset) + count > scene.voxel_esdf_data.size()) {
        err = "VoxelGridHeader data_offset + volume exceeds voxel_esdf_data size";
        return false;
      }
    }

    const int total = batch_size * S;
    VkBufferHandle sph_buf, cub_buf, cap_buf, cyl_buf, vhdr_buf, vdat_buf, dist_buf, grad_buf;
    auto destroy_temps = [&]() {
      destroy_buffer(sph_buf);
      destroy_buffer(cub_buf);
      destroy_buffer(cap_buf);
      destroy_buffer(cyl_buf);
      destroy_buffer(vhdr_buf);
      destroy_buffer(vdat_buf);
      destroy_buffer(dist_buf);
      destroy_buffer(grad_buf);
    };

    if (!create_storage_buffer(robot_spheres.size() * sizeof(float), robot_spheres.data(), sph_buf, err) ||
        !create_storage_buffer(scene.cuboids.size() * sizeof(CuboidObstacle), scene.cuboids.empty() ? nullptr : scene.cuboids.data(), cub_buf, err) ||
        !create_storage_buffer(scene.capsules.size() * sizeof(CapsuleObstacle), scene.capsules.empty() ? nullptr : scene.capsules.data(), cap_buf, err) ||
        !create_storage_buffer(scene.cylinders.size() * sizeof(CylinderObstacle), scene.cylinders.empty() ? nullptr : scene.cylinders.data(), cyl_buf, err) ||
        !create_storage_buffer(scene.voxel_grids.size() * sizeof(VoxelGridHeader), scene.voxel_grids.empty() ? nullptr : scene.voxel_grids.data(), vhdr_buf, err) ||
        !create_storage_buffer(scene.voxel_esdf_data.size() * sizeof(float), scene.voxel_esdf_data.empty() ? nullptr : scene.voxel_esdf_data.data(), vdat_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(total) * sizeof(float), nullptr, dist_buf, err) ||
        !create_storage_buffer(static_cast<std::size_t>(total * 4) * sizeof(float), nullptr, grad_buf, err)) {
      destroy_temps();
      return false;
    }

    const std::vector<VkBufferHandle*> bindings = {
        &sph_buf,
        &cub_buf,
        &cap_buf,
        &cyl_buf,
        &vhdr_buf,
        &vdat_buf,
        &dist_buf,
        &grad_buf,
    };

    const SceneCollisionPushConstants pc{
        total,
        static_cast<std::int32_t>(scene.cuboids.size()),
        static_cast<std::int32_t>(scene.capsules.size()),
        static_cast<std::int32_t>(scene.cylinders.size()),
        static_cast<std::int32_t>(scene.voxel_grids.size()),
        weight,
        activation_distance,
    };
    const std::uint32_t groups_x =
        (static_cast<std::uint32_t>(total) + TargetLimits::kPreferredWorkGroupSizeX - 1u) /
        TargetLimits::kPreferredWorkGroupSizeX;

    if (!dispatch_sync(scene_pipe_, bindings, &pc, sizeof(pc), groups_x, err)) {
      destroy_temps();
      return false;
    }

    out.distances.resize(static_cast<std::size_t>(total));
    out.sphere_gradients.resize(static_cast<std::size_t>(total * 4));
    std::memcpy(out.distances.data(), dist_buf.mapped, out.distances.size() * sizeof(float));
    std::memcpy(out.sphere_gradients.data(), grad_buf.mapped, out.sphere_gradients.size() * sizeof(float));

    destroy_temps();
    return true;
  }

 private:
  bool create_instance(bool enable_validation, std::string& err) {
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "vkrobo";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.pEngineName = "vkrobo";
    app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> layers;
    std::vector<const char*> extensions;
    if (enable_validation) {
      std::uint32_t layer_count = 0;
      vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
      std::vector<VkLayerProperties> avail(layer_count);
      vkEnumerateInstanceLayerProperties(&layer_count, avail.data());
      bool found = false;
      for (const auto& lp : avail) {
        if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
          found = true;
          break;
        }
      }
      if (!found) {
        err = "VK_LAYER_KHRONOS_validation requested but not available";
        return false;
      }
      layers.push_back("VK_LAYER_KHRONOS_validation");
      extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app_info;
    ci.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
    ci.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
    ci.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
    ci.ppEnabledExtensionNames = extensions.empty() ? nullptr : extensions.data();

    if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS) {
      err = "vkCreateInstance failed";
      return false;
    }

    if (enable_validation) {
      auto create_fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
      if (create_fn != nullptr) {
        VkDebugUtilsMessengerCreateInfoEXT dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        dci.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        dci.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dci.pfnUserCallback = debug_callback;
        dci.pUserData = &validation_errors_;
        create_fn(instance_, &dci, nullptr, &debug_messenger_);
      }
    }
    return true;
  }

  bool select_device_and_queue(std::string& err) {
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    if (count == 0) {
      err = "No Vulkan physical devices found";
      return false;
    }
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());

    int best_score = -1;
    for (VkPhysicalDevice dev : devices) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(dev, &props);
      std::uint32_t qcount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, nullptr);
      std::vector<VkQueueFamilyProperties> qprops(qcount);
      vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, qprops.data());

      int chosen_q = -1;
      for (std::uint32_t i = 0; i < qcount; ++i) {
        if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
          chosen_q = static_cast<int>(i);
          break;
        }
      }
      if (chosen_q < 0) continue;

      const int score = score_device_type(props.deviceType);
      if (score > best_score) {
        best_score = score;
        physical_device_ = dev;
        compute_queue_family_ = static_cast<std::uint32_t>(chosen_q);
        device_name_ = props.deviceName;
      }
    }
    if (physical_device_ == VK_NULL_HANDLE) {
      err = "No Vulkan physical device with a compute queue found";
      return false;
    }

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (vkCreateDevice(physical_device_, &dci, nullptr, &device_) != VK_SUCCESS) {
      err = "vkCreateDevice failed";
      return false;
    }
    vkGetDeviceQueue(device_, compute_queue_family_, 0, &compute_queue_);
    return true;
  }

  bool create_command_and_descriptor_pools(std::string& err) {
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = compute_queue_family_;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
      err = "vkCreateCommandPool failed";
      return false;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 128;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 32;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
      err = "vkCreateDescriptorPool failed";
      return false;
    }
    return true;
  }

  std::int32_t find_memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
    std::int32_t fallback = -1;
    for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) == 0) continue;
      const VkMemoryPropertyFlags flags = mem_props.memoryTypes[i].propertyFlags;
      if ((flags & required) == required) {
        if ((flags & preferred) == preferred) {
          return static_cast<std::int32_t>(i);
        }
        if (fallback < 0) fallback = static_cast<std::int32_t>(i);
      }
    }
    return fallback;
  }

  bool create_storage_buffer(
      std::size_t byte_size,
      const void* initial_data,
      VkBufferHandle& out,
      std::string& err) {
    const std::size_t alloc_size = (byte_size == 0) ? 16u : byte_size;
    if (alloc_size > TargetLimits::kMaxStorageBufferRangeBytes) {
      err = "Requested SSBO exceeds Adreno A623 128 MiB maxStorageBufferRange";
      return false;
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
      err = "vkCreateBuffer failed";
      return false;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    const std::int32_t mem_idx = find_memory_type(
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_idx < 0) {
      err = "Failed to find HOST_VISIBLE | HOST_COHERENT memory type";
      destroy_buffer(out);
      return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = static_cast<std::uint32_t>(mem_idx);
    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
      err = "vkAllocateMemory failed";
      destroy_buffer(out);
      return false;
    }
    if (vkBindBufferMemory(device_, out.buffer, out.memory, 0) != VK_SUCCESS) {
      err = "vkBindBufferMemory failed";
      destroy_buffer(out);
      return false;
    }
    if (vkMapMemory(device_, out.memory, 0, alloc_size, 0, &out.mapped) != VK_SUCCESS) {
      err = "vkMapMemory failed";
      destroy_buffer(out);
      return false;
    }
    out.size = alloc_size;
    if (initial_data != nullptr && byte_size > 0) {
      std::memcpy(out.mapped, initial_data, byte_size);
    } else {
      std::memset(out.mapped, 0, alloc_size);
    }
    return true;
  }

  void destroy_buffer(VkBufferHandle& h) {
    if (device_ == VK_NULL_HANDLE) return;
    if (h.mapped != nullptr && h.memory != VK_NULL_HANDLE) {
      vkUnmapMemory(device_, h.memory);
      h.mapped = nullptr;
    }
    if (h.buffer != VK_NULL_HANDLE) {
      vkDestroyBuffer(device_, h.buffer, nullptr);
      h.buffer = VK_NULL_HANDLE;
    }
    if (h.memory != VK_NULL_HANDLE) {
      vkFreeMemory(device_, h.memory, nullptr);
      h.memory = VK_NULL_HANDLE;
    }
    h.size = 0;
  }

  bool upload_static_artifact(std::string& err) {
    return create_storage_buffer(artifact_.fixed_transforms.size() * sizeof(float), artifact_.fixed_transforms.data(), buf_fixed_transforms_, err) &&
           create_storage_buffer(artifact_.joint_map_type.size() * sizeof(std::int32_t), artifact_.joint_map_type.data(), buf_joint_map_type_, err) &&
           create_storage_buffer(artifact_.joint_map.size() * sizeof(std::int32_t), artifact_.joint_map.data(), buf_joint_map_, err) &&
           create_storage_buffer(artifact_.link_map.size() * sizeof(std::int32_t), artifact_.link_map.data(), buf_link_map_, err) &&
           create_storage_buffer(artifact_.tool_frame_map.size() * sizeof(std::int32_t), artifact_.tool_frame_map.data(), buf_tool_frame_map_, err) &&
           create_storage_buffer(artifact_.joint_offset_map.size() * sizeof(float), artifact_.joint_offset_map.data(), buf_joint_offset_map_, err) &&
           create_storage_buffer(artifact_.tool_joint_links_offsets.size() * sizeof(std::int32_t), artifact_.tool_joint_links_offsets.data(), buf_tj_offsets_, err) &&
           create_storage_buffer(artifact_.tool_joint_links_data.size() * sizeof(std::int32_t), artifact_.tool_joint_links_data.data(), buf_tj_data_, err) &&
           create_storage_buffer(artifact_.link_sphere_map.size() * sizeof(std::int32_t), artifact_.link_sphere_map.data(), buf_link_sphere_map_, err) &&
           create_storage_buffer(artifact_.link_spheres.size() * sizeof(float), artifact_.link_spheres.data(), buf_link_spheres_, err) &&
           create_storage_buffer(artifact_.self_collision_pairs.size() * sizeof(std::int32_t), artifact_.self_collision_pairs.data(), buf_sc_pairs_, err) &&
           create_storage_buffer(artifact_.self_collision_offsets.size() * sizeof(float), artifact_.self_collision_offsets.data(), buf_sc_offsets_, err);
  }

  bool create_pipeline(
      const std::string& spv_path,
      std::uint32_t binding_count,
      std::uint32_t push_constant_size,
      ComputePipelineHandle& out,
      std::string& err) {
    std::vector<std::uint32_t> code;
    if (!read_spirv(spv_path, code, err)) return false;

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code.size() * sizeof(std::uint32_t);
    smci.pCode = code.data();
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &shader_mod) != VK_SUCCESS) {
      err = "vkCreateShaderModule failed for " + spv_path;
      return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_count);
    for (std::uint32_t i = 0; i < binding_count; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = binding_count;
    dslci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &out.set_layout) != VK_SUCCESS) {
      vkDestroyShaderModule(device_, shader_mod, nullptr);
      err = "vkCreateDescriptorSetLayout failed";
      return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_constant_size;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out.set_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &out.layout) != VK_SUCCESS) {
      vkDestroyShaderModule(device_, shader_mod, nullptr);
      err = "vkCreatePipelineLayout failed";
      return false;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = shader_mod;
    cpci.stage.pName = "main";
    cpci.layout = out.layout;
    const VkResult res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &out.pipeline);
    vkDestroyShaderModule(device_, shader_mod, nullptr);
    if (res != VK_SUCCESS) {
      err = "vkCreateComputePipelines failed for " + spv_path;
      return false;
    }
    return true;
  }

  void destroy_pipeline(ComputePipelineHandle& p) {
    if (device_ == VK_NULL_HANDLE) return;
    if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, p.pipeline, nullptr);
    if (p.layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, p.layout, nullptr);
    if (p.set_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, p.set_layout, nullptr);
    p = ComputePipelineHandle{};
  }

  bool dispatch_sync(
      const ComputePipelineHandle& pipe,
      const std::vector<VkBufferHandle*>& buffers,
      const void* push_data,
      std::uint32_t push_size,
      std::uint32_t groups_x,
      std::string& err) {
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &pipe.set_layout;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(device_, &dsai, &dset) != VK_SUCCESS) {
      err = "vkAllocateDescriptorSets failed";
      return false;
    }

    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      infos[i].buffer = buffers[i]->buffer;
      infos[i].offset = 0;
      infos[i].range = buffers[i]->size;
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = dset;
      writes[i].dstBinding = static_cast<std::uint32_t>(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &cbai, &cmd) != VK_SUCCESS) {
      vkFreeDescriptorSets(device_, desc_pool_, 1, &dset);
      err = "vkAllocateCommandBuffers failed";
      return false;
    }

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS) {
      vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
      vkFreeDescriptorSets(device_, desc_pool_, 1, &dset);
      err = "vkBeginCommandBuffer failed";
      return false;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &dset, 0, nullptr);
    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
    vkCmdDispatch(cmd, groups_x, 1, 1);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
      vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
      vkFreeDescriptorSets(device_, desc_pool_, 1, &dset);
      err = "vkEndCommandBuffer failed";
      return false;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(device_, &fci, nullptr, &fence) != VK_SUCCESS) {
      vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
      vkFreeDescriptorSets(device_, desc_pool_, 1, &dset);
      err = "vkCreateFence failed";
      return false;
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult sub_res = vkQueueSubmit(compute_queue_, 1, &si, fence);
    if (sub_res == VK_SUCCESS) {
      sub_res = vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
    vkFreeDescriptorSets(device_, desc_pool_, 1, &dset);

    if (sub_res != VK_SUCCESS) {
      err = "vkQueueSubmit or vkWaitForFences failed";
      return false;
    }
    return true;
  }

  void cleanup() {
    if (device_ != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(device_);
      destroy_pipeline(kin_pipe_);
      destroy_pipeline(sc_pipe_);
      destroy_pipeline(scene_pipe_);
      destroy_buffer(buf_fixed_transforms_);
      destroy_buffer(buf_joint_map_type_);
      destroy_buffer(buf_joint_map_);
      destroy_buffer(buf_link_map_);
      destroy_buffer(buf_tool_frame_map_);
      destroy_buffer(buf_joint_offset_map_);
      destroy_buffer(buf_tj_offsets_);
      destroy_buffer(buf_tj_data_);
      destroy_buffer(buf_link_sphere_map_);
      destroy_buffer(buf_link_spheres_);
      destroy_buffer(buf_sc_pairs_);
      destroy_buffer(buf_sc_offsets_);
      if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
      if (cmd_pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, cmd_pool_, nullptr);
      vkDestroyDevice(device_, nullptr);
      device_ = VK_NULL_HANDLE;
    }
    if (debug_messenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
      auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
      if (destroy_fn != nullptr) {
        destroy_fn(instance_, debug_messenger_, nullptr);
      }
      debug_messenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
      vkDestroyInstance(instance_, nullptr);
      instance_ = VK_NULL_HANDLE;
    }
  }

  RobotArtifact artifact_;
  std::string device_name_;
  std::atomic<std::uint32_t> validation_errors_{0u};

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  std::uint32_t compute_queue_family_ = 0;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue compute_queue_ = VK_NULL_HANDLE;
  VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

  ComputePipelineHandle kin_pipe_{};
  ComputePipelineHandle sc_pipe_{};
  ComputePipelineHandle scene_pipe_{};

  VkBufferHandle buf_fixed_transforms_{};
  VkBufferHandle buf_joint_map_type_{};
  VkBufferHandle buf_joint_map_{};
  VkBufferHandle buf_link_map_{};
  VkBufferHandle buf_tool_frame_map_{};
  VkBufferHandle buf_joint_offset_map_{};
  VkBufferHandle buf_tj_offsets_{};
  VkBufferHandle buf_tj_data_{};
  VkBufferHandle buf_link_sphere_map_{};
  VkBufferHandle buf_link_spheres_{};
  VkBufferHandle buf_sc_pairs_{};
  VkBufferHandle buf_sc_offsets_{};
};

}  // namespace

std::unique_ptr<ComputeBackend> create_vulkan_backend(
    const RobotArtifact& artifact,
    const std::string& spirv_dir,
    bool enable_validation,
    std::string& error_out) {
  auto backend = std::make_unique<VulkanBackend>(artifact);
  if (!backend->init(spirv_dir, enable_validation, error_out)) {
    return nullptr;
  }
  return backend;
}

#endif

}  // namespace vkrobo
