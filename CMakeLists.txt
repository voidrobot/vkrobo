# SPDX-FileCopyrightText: Copyright (c) 2026 voidrobot / vkrobo contributors.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)

project(vkrobo VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(VKROBO_ENABLE_VULKAN "Enable Vulkan Compute backend" ON)
option(VKROBO_COMPILE_SHADERS "Compile compute shaders to SPIR-V offline" ON)
option(VKROBO_BUILD_TESTS "Build vkrobo C++ unit tests" ON)
option(VKROBO_BUILD_GOLDEN_TESTS "Build offline cuRobo v0.9.0 golden-fixture C++ tests (requires tests/golden/)" ON)
option(VKROBO_BUILD_PYTHON "Build pybind11 Python native extension (_vkrobo_native)" ON)

set(VKROBO_SPIRV_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${VKROBO_SPIRV_DIR}")

# ---------------------------------------------------------------------------
# Vulkan discovery (zero CUDA / zero PyTorch dependency)
# ---------------------------------------------------------------------------
set(VKROBO_HAS_VULKAN 0)
if(VKROBO_ENABLE_VULKAN)
  if(CMAKE_CROSSCOMPILING)
    # Cross-compiling without an aarch64 Vulkan sysroot still validates header/CPU build.
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
      set(VKROBO_HAS_VULKAN 1)
    else()
      message(STATUS "vkrobo: Vulkan library not found in cross-compile sysroot; configuring CPU-only target.")
    endif()
  else()
    find_package(Vulkan REQUIRED)
    set(VKROBO_HAS_VULKAN 1)
  endif()
endif()

# ---------------------------------------------------------------------------
# Offline SPIR-V shader compiler discovery (glslc preferred, glslangValidator fallback)
# ---------------------------------------------------------------------------
set(VKROBO_SHADER_COMPILER "")
set(VKROBO_SHADER_COMPILER_KIND "")
if(VKROBO_COMPILE_SHADERS)
  find_program(VKROBO_GLSLC NAMES glslc)
  find_program(VKROBO_GLSLANG NAMES glslangValidator)
  if(VKROBO_GLSLC)
    set(VKROBO_SHADER_COMPILER "${VKROBO_GLSLC}")
    set(VKROBO_SHADER_COMPILER_KIND "glslc")
  elseif(VKROBO_GLSLANG)
    set(VKROBO_SHADER_COMPILER "${VKROBO_GLSLANG}")
    set(VKROBO_SHADER_COMPILER_KIND "glslangValidator")
  else()
    message(FATAL_ERROR "vkrobo: Neither glslc nor glslangValidator found. Disable with -DVKROBO_COMPILE_SHADERS=OFF or install glslc/glslang-tools.")
  endif()
  message(STATUS "vkrobo: Using SPIR-V compiler (${VKROBO_SHADER_COMPILER_KIND}): ${VKROBO_SHADER_COMPILER}")
endif()

function(vkrobo_add_compute_shader TARGET_NAME SHADER_SRC)
  if(NOT VKROBO_COMPILE_SHADERS)
    return()
  endif()
  get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME)
  set(SPIRV_OUT "${VKROBO_SPIRV_DIR}/${SHADER_NAME}.spv")
  if(VKROBO_SHADER_COMPILER_KIND STREQUAL "glslc")
    add_custom_command(
      OUTPUT "${SPIRV_OUT}"
      COMMAND "${VKROBO_SHADER_COMPILER}"
              --target-env=vulkan1.3
              -O
              -o "${SPIRV_OUT}"
              "${CMAKE_CURRENT_SOURCE_DIR}/${SHADER_SRC}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${SHADER_SRC}"
      COMMENT "Compiling SPIR-V (glslc): ${SHADER_SRC}"
      VERBATIM
    )
  else()
    add_custom_command(
      OUTPUT "${SPIRV_OUT}"
      COMMAND "${VKROBO_SHADER_COMPILER}"
              -V
              --target-env vulkan1.3
              -o "${SPIRV_OUT}"
              "${CMAKE_CURRENT_SOURCE_DIR}/${SHADER_SRC}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${SHADER_SRC}"
      COMMENT "Compiling SPIR-V (glslangValidator): ${SHADER_SRC}"
      VERBATIM
    )
  endif()
  add_custom_target("${TARGET_NAME}" DEPENDS "${SPIRV_OUT}")
endfunction()

vkrobo_add_compute_shader(vkrobo_shader_noop vkrobo/shaders/noop.comp)
vkrobo_add_compute_shader(vkrobo_shader_kinematics vkrobo/shaders/kinematics_forward.comp)
vkrobo_add_compute_shader(vkrobo_shader_kinematics_bwd vkrobo/shaders/kinematics_backward.comp)
vkrobo_add_compute_shader(vkrobo_shader_self_collision vkrobo/shaders/self_collision.comp)
vkrobo_add_compute_shader(vkrobo_shader_scene_collision vkrobo/shaders/scene_collision.comp)
vkrobo_add_compute_shader(vkrobo_shader_scene_collision_swept vkrobo/shaders/scene_collision_swept.comp)
vkrobo_add_compute_shader(vkrobo_shader_pose_cost vkrobo/shaders/pose_cost.comp)
vkrobo_add_compute_shader(vkrobo_shader_bound_cost vkrobo/shaders/bound_cost.comp)
vkrobo_add_compute_shader(vkrobo_shader_lbfgs_prepare vkrobo/shaders/lbfgs_prepare.comp)
vkrobo_add_compute_shader(vkrobo_shader_line_search vkrobo/shaders/line_search.comp)
vkrobo_add_compute_shader(vkrobo_shader_lbfgs_step vkrobo/shaders/lbfgs_step.comp)
vkrobo_add_compute_shader(vkrobo_shader_bspline_fwd vkrobo/shaders/bspline_forward.comp)
vkrobo_add_compute_shader(vkrobo_shader_bspline_bwd vkrobo/shaders/bspline_backward.comp)
vkrobo_add_compute_shader(vkrobo_shader_bspline_dt vkrobo/shaders/bspline_time_scaled_dt.comp)
vkrobo_add_compute_shader(vkrobo_shader_cspace_cost vkrobo/shaders/cspace_state_cost.comp)
vkrobo_add_compute_shader(vkrobo_shader_rnea_fwd vkrobo/shaders/rnea_forward.comp)
vkrobo_add_compute_shader(vkrobo_shader_cost_reduce vkrobo/shaders/trajopt_cost_reduce.comp)
vkrobo_add_compute_shader(vkrobo_shader_mesh_sdf vkrobo/shaders/mesh_sdf_query.comp)
vkrobo_add_compute_shader(vkrobo_shader_scene_mesh_collision vkrobo/shaders/scene_mesh_collision.comp)
vkrobo_add_compute_shader(vkrobo_shader_scene_mesh_collision_swept vkrobo/shaders/scene_mesh_collision_swept.comp)
vkrobo_add_compute_shader(vkrobo_shader_pba3d_flood_z vkrobo/shaders/pba3d_flood_z.comp)
vkrobo_add_compute_shader(vkrobo_shader_pba3d_maurer vkrobo/shaders/pba3d_maurer_axis.comp)
vkrobo_add_compute_shader(vkrobo_shader_pba3d_color vkrobo/shaders/pba3d_color_axis.comp)
vkrobo_add_compute_shader(vkrobo_shader_filter_depth vkrobo/shaders/filter_depth.comp)
vkrobo_add_compute_shader(vkrobo_shader_crba_fwd vkrobo/shaders/crba_forward.comp)
vkrobo_add_compute_shader(vkrobo_shader_crba_bwd vkrobo/shaders/crba_backward.comp)
vkrobo_add_compute_shader(vkrobo_shader_rnea_bwd vkrobo/shaders/rnea_backward.comp)

# ---------------------------------------------------------------------------
# Core library target: libvkrobo
# ---------------------------------------------------------------------------
add_library(vkrobo SHARED
  vkrobo/src/advanced_costs_planners.cpp
  vkrobo/src/artifact.cpp
  vkrobo/src/attachment.cpp
  vkrobo/src/c_api.cpp
  vkrobo/src/control_utilities.cpp
  vkrobo/src/cpu_backend.cpp
  vkrobo/src/extended_optimizers.cpp
  vkrobo/src/grasp_collision.cpp
  vkrobo/src/inverse_kinematics.cpp
  vkrobo/src/joint_target_servo.cpp
  vkrobo/src/mapper3d.cpp
  vkrobo/src/mesh_bvh.cpp
  vkrobo/src/motion_planner.cpp
  vkrobo/src/motion_retargeter.cpp
  vkrobo/src/mpc.cpp
  vkrobo/src/pose_calibration.cpp
  vkrobo/src/robot_loader.cpp
  vkrobo/src/robot_segmenter.cpp
  vkrobo/src/rrt.cpp
  vkrobo/src/sphere_fit.cpp
  vkrobo/src/trajectory_optimization.cpp
  vkrobo/src/trajectory_seed_fitter.cpp
  vkrobo/src/trajectory_timeopt.cpp
  vkrobo/src/version.cpp
  vkrobo/src/vulkan_backend.cpp
)

add_library(vkrobo::vkrobo ALIAS vkrobo)

set_target_properties(vkrobo PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
)

target_include_directories(vkrobo
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/vkrobo/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_definitions(vkrobo
  PUBLIC
    VKROBO_HAS_VULKAN=${VKROBO_HAS_VULKAN}
  PRIVATE
    VKROBO_BUILD=1
)

target_compile_options(vkrobo
  PRIVATE
    -Wall -Wextra -Wpedantic
)

if(VKROBO_HAS_VULKAN)
  target_link_libraries(vkrobo PUBLIC Vulkan::Vulkan)
endif()

if(VKROBO_COMPILE_SHADERS)
  add_dependencies(vkrobo
    vkrobo_shader_noop
    vkrobo_shader_kinematics
    vkrobo_shader_kinematics_bwd
    vkrobo_shader_self_collision
    vkrobo_shader_scene_collision
    vkrobo_shader_scene_collision_swept
    vkrobo_shader_pose_cost
    vkrobo_shader_bound_cost
    vkrobo_shader_lbfgs_prepare
    vkrobo_shader_line_search
    vkrobo_shader_lbfgs_step
    vkrobo_shader_bspline_fwd
    vkrobo_shader_bspline_bwd
    vkrobo_shader_bspline_dt
    vkrobo_shader_cspace_cost
    vkrobo_shader_rnea_fwd
    vkrobo_shader_cost_reduce
    vkrobo_shader_mesh_sdf
    vkrobo_shader_scene_mesh_collision
    vkrobo_shader_scene_mesh_collision_swept
    vkrobo_shader_pba3d_flood_z
    vkrobo_shader_pba3d_maurer
    vkrobo_shader_pba3d_color
    vkrobo_shader_filter_depth
    vkrobo_shader_crba_fwd
    vkrobo_shader_crba_bwd
    vkrobo_shader_rnea_bwd
  )
endif()

# ---------------------------------------------------------------------------
# Product C++ Unit Tests (zero dependency on tests/golden/)
# ---------------------------------------------------------------------------
include(CTest)
if(VKROBO_BUILD_TESTS AND BUILD_TESTING)
  set(VKROBO_FRANKA_ARTIFACT "${CMAKE_CURRENT_SOURCE_DIR}/assets/artifacts/franka")
  set(VKROBO_DUAL_UR10E_ARTIFACT "${CMAKE_CURRENT_SOURCE_DIR}/assets/artifacts/dual_ur10e")

  add_executable(vkrobo_smoke_test vkrobo/tests/smoke_test.cpp)
  target_link_libraries(vkrobo_smoke_test PRIVATE vkrobo::vkrobo)
  add_test(NAME vkrobo_smoke_test COMMAND vkrobo_smoke_test)

  add_executable(vkrobo_legacy_unit_test vkrobo/tests/legacy_unit_test.cpp)
  target_link_libraries(vkrobo_legacy_unit_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_legacy_unit_test
    COMMAND vkrobo_legacy_unit_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase3a_legacy_unit_test vkrobo/tests/phase3a_legacy_unit_test.cpp)
  target_link_libraries(vkrobo_phase3a_legacy_unit_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase3a_legacy_unit_test
    COMMAND vkrobo_phase3a_legacy_unit_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase4b_utilities_dualarm_test vkrobo/tests/phase4b_utilities_dualarm_test.cpp)
  target_link_libraries(vkrobo_phase4b_utilities_dualarm_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase4b_utilities_dualarm_test
    COMMAND vkrobo_phase4b_utilities_dualarm_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_DUAL_UR10E_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase5c_golden_test vkrobo/tests/phase5c_golden_test.cpp)
  target_link_libraries(vkrobo_phase5c_golden_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase5c_golden_test
    COMMAND vkrobo_phase5c_golden_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase5e_golden_test vkrobo/tests/phase5e_golden_test.cpp)
  target_link_libraries(vkrobo_phase5e_golden_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase5e_golden_test
    COMMAND vkrobo_phase5e_golden_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase5f_golden_test vkrobo/tests/phase5f_golden_test.cpp)
  target_link_libraries(vkrobo_phase5f_golden_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase5f_golden_test
    COMMAND vkrobo_phase5f_golden_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase5g_golden_test vkrobo/tests/phase5g_golden_test.cpp)
  target_link_libraries(vkrobo_phase5g_golden_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase5g_golden_test
    COMMAND vkrobo_phase5g_golden_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase5_legacy_mapper_calib_test vkrobo/tests/phase5_legacy_mapper_calib_test.cpp)
  target_link_libraries(vkrobo_phase5_legacy_mapper_calib_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase5_legacy_mapper_calib_test
    COMMAND vkrobo_phase5_legacy_mapper_calib_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase5_legacy_dyn_opt_test vkrobo/tests/phase5_legacy_dyn_opt_test.cpp)
  target_link_libraries(vkrobo_phase5_legacy_dyn_opt_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase5_legacy_dyn_opt_test
    COMMAND vkrobo_phase5_legacy_dyn_opt_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_DUAL_UR10E_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_phase5_legacy_cost_ctrl_test vkrobo/tests/phase5_legacy_cost_ctrl_test.cpp)
  target_link_libraries(vkrobo_phase5_legacy_cost_ctrl_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_phase5_legacy_cost_ctrl_test
    COMMAND vkrobo_phase5_legacy_cost_ctrl_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_config_overrides_test vkrobo/tests/config_overrides_test.cpp)
  target_link_libraries(vkrobo_config_overrides_test PRIVATE vkrobo::vkrobo)
  add_test(
    NAME vkrobo_config_overrides_test
    COMMAND vkrobo_config_overrides_test
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_FRANKA_ARTIFACT}"
            "${VKROBO_SPIRV_DIR}"
  )

  add_executable(vkrobo_ab_bench vkrobo/tools/vkrobo_ab_bench.cpp)
  target_link_libraries(vkrobo_ab_bench PRIVATE vkrobo::vkrobo)

  # -------------------------------------------------------------------------
  # Offline cuRobo v0.9.0 Golden-Fixture Tests (isolated under tests/golden/)
  # Disable with -DVKROBO_BUILD_GOLDEN_TESTS=OFF when removing tests/golden/.
  # -------------------------------------------------------------------------
  if(VKROBO_BUILD_GOLDEN_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden")
    add_executable(vkrobo_phase1_golden_test vkrobo/tests/phase1_golden_test.cpp)
    target_link_libraries(vkrobo_phase1_golden_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase1_golden_test
      COMMAND vkrobo_phase1_golden_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090"
              "${VKROBO_SPIRV_DIR}"
    )

    add_executable(vkrobo_phase2_golden_test vkrobo/tests/phase2_golden_test.cpp)
    target_link_libraries(vkrobo_phase2_golden_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase2_golden_test
      COMMAND vkrobo_phase2_golden_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090/robot_artifact"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase2_ik_franka_v090"
              "${VKROBO_SPIRV_DIR}"
    )

    add_executable(vkrobo_phase3a_golden_test vkrobo/tests/phase3a_golden_test.cpp)
    target_link_libraries(vkrobo_phase3a_golden_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase3a_golden_test
      COMMAND vkrobo_phase3a_golden_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090/robot_artifact"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase3a_trajopt_franka_v090"
              "${VKROBO_SPIRV_DIR}"
    )

    add_executable(vkrobo_phase3b_legacy_unit_test vkrobo/tests/phase3b_legacy_unit_test.cpp)
    target_link_libraries(vkrobo_phase3b_legacy_unit_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase3b_legacy_unit_test
      COMMAND vkrobo_phase3b_legacy_unit_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase3a_trajopt_franka_v090"
              "${VKROBO_SPIRV_DIR}"
    )

    add_executable(vkrobo_phase4_golden_test vkrobo/tests/phase4_golden_test.cpp)
    target_link_libraries(vkrobo_phase4_golden_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase4_golden_test
      COMMAND vkrobo_phase4_golden_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090/robot_artifact"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase4_mpc_franka_v090"
              "${VKROBO_SPIRV_DIR}"
    )

    add_executable(vkrobo_phase4_legacy_unit_test vkrobo/tests/phase4_legacy_unit_test.cpp)
    target_link_libraries(vkrobo_phase4_legacy_unit_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase4_legacy_unit_test
      COMMAND vkrobo_phase4_legacy_unit_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090/robot_artifact"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase3a_trajopt_franka_v090"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase4_mpc_franka_v090"
              "${VKROBO_SPIRV_DIR}"
    )

    add_executable(vkrobo_phase5a_golden_test vkrobo/tests/phase5a_golden_test.cpp)
    target_link_libraries(vkrobo_phase5a_golden_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase5a_golden_test
      COMMAND vkrobo_phase5a_golden_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090/robot_artifact"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase5a_mesh_v090"
              "${VKROBO_SPIRV_DIR}"
    )

    add_executable(vkrobo_phase5b_golden_test vkrobo/tests/phase5b_golden_test.cpp)
    target_link_libraries(vkrobo_phase5b_golden_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase5b_golden_test
      COMMAND vkrobo_phase5b_golden_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090/robot_artifact"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase5b_mapper_v090"
              "${VKROBO_SPIRV_DIR}"
    )

    add_executable(vkrobo_phase5d_golden_test vkrobo/tests/phase5d_golden_test.cpp)
    target_link_libraries(vkrobo_phase5d_golden_test PRIVATE vkrobo::vkrobo)
    add_test(
      NAME vkrobo_phase5d_golden_test
      COMMAND vkrobo_phase5d_golden_test
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase1_franka_v090/robot_artifact"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase3a_trajopt_franka_v090"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/phase5d_dynamics_v090"
              "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/dual_ur10e_artifact"
              "${VKROBO_SPIRV_DIR}"
    )
    # Force pure GPU shader execution in CTest golden suites so every Vulkan shader & validation check runs.
    set_tests_properties(
      vkrobo_phase4b_utilities_dualarm_test
      vkrobo_phase5c_golden_test
      vkrobo_phase5e_golden_test
      vkrobo_phase5f_golden_test
      vkrobo_phase5g_golden_test
      vkrobo_phase1_golden_test
      vkrobo_phase2_golden_test
      vkrobo_phase3a_golden_test
      vkrobo_phase3b_legacy_unit_test
      vkrobo_phase4_golden_test
      vkrobo_phase4_legacy_unit_test
      vkrobo_phase5a_golden_test
      vkrobo_phase5b_golden_test
      vkrobo_phase5d_golden_test
      PROPERTIES ENVIRONMENT "VKROBO_EXEC_POLICY=gpu_only"
    )
  endif()
endif()

# ---------------------------------------------------------------------------
# Python Native Extension (_vkrobo_native via pybind11, zero PyTorch/CUDA)
# ---------------------------------------------------------------------------
if(VKROBO_BUILD_PYTHON AND NOT CMAKE_CROSSCOMPILING)
  find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_vkrobo_native
    vkrobo/python_bindings/bindings_module.cpp
    vkrobo/python_bindings/bindings_core.cpp
    vkrobo/python_bindings/bindings_solvers.cpp
    vkrobo/python_bindings/bindings_perception.cpp
  )
  target_link_libraries(_vkrobo_native PRIVATE vkrobo::vkrobo)
  target_compile_definitions(_vkrobo_native PRIVATE
    VKROBO_DEFAULT_SPIRV_DIR="${VKROBO_SPIRV_DIR}"
  )
  set_target_properties(_vkrobo_native PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
  )
endif()

# ---------------------------------------------------------------------------
# Install & Packaging (Python Wheel via scikit-build-core vs C++ find_package)
# ---------------------------------------------------------------------------
if(DEFINED SKBUILD)
  install(TARGETS vkrobo
    LIBRARY DESTINATION vkrobo
    RUNTIME DESTINATION vkrobo
  )
  if(TARGET _vkrobo_native)
    install(TARGETS _vkrobo_native
      LIBRARY DESTINATION vkrobo
    )
  endif()
  if(VKROBO_COMPILE_SHADERS)
    install(DIRECTORY "${VKROBO_SPIRV_DIR}/"
      DESTINATION vkrobo/shaders
      FILES_MATCHING PATTERN "*.spv"
    )
  endif()
  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/assets/"
    DESTINATION vkrobo/assets
  )
else()
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  install(TARGETS vkrobo
    EXPORT vkroboTargets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  )
  install(DIRECTORY vkrobo/include/vkrobo DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  set(VKROBO_INSTALL_SHADER_DIR "${CMAKE_INSTALL_DATADIR}/vkrobo/shaders")
  if(VKROBO_COMPILE_SHADERS)
    install(DIRECTORY "${VKROBO_SPIRV_DIR}/"
      DESTINATION "${VKROBO_INSTALL_SHADER_DIR}"
      FILES_MATCHING PATTERN "*.spv"
    )
  endif()

  install(EXPORT vkroboTargets
    FILE vkroboTargets.cmake
    NAMESPACE vkrobo::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/vkrobo"
  )

  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkroboConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/vkroboConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/vkrobo"
    PATH_VARS VKROBO_INSTALL_SHADER_DIR
  )
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/vkroboConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
  )
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/vkroboConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/vkroboConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/vkrobo"
  )
endif()
