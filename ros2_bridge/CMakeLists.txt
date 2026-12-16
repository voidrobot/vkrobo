cmake_minimum_required(VERSION 3.20)
project(vkrobo_ros2_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(vkrobo REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(vkrobo_ros2_e2e_node vkrobo_ros2_e2e_node.cpp)
target_link_libraries(vkrobo_ros2_e2e_node PRIVATE vkrobo::vkrobo rclcpp::rclcpp ${rosgraph_msgs_TARGETS} ${sensor_msgs_TARGETS})

add_executable(vkrobo_ros2_showcase_demo vkrobo_ros2_showcase_demo.cpp)
target_link_libraries(vkrobo_ros2_showcase_demo PRIVATE
  vkrobo::vkrobo
  rclcpp::rclcpp
  ${geometry_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${std_msgs_TARGETS}
)
