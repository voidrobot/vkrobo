# Multi-stage development, testing, and reference-comparison Docker environment for vkrobo.
#
# Targets:
#   - dev       : Pure ROS 2 Jazzy + RViz2 + Vulkan Compute (no NVIDIA/CUDA dependency).
#   - isaac-ros : Extends dev with NVIDIA CUDA + Isaac ROS release-4.6 repositories for host A/B comparison.
#
# Build examples (from ws/vkrobo root):
#   docker compose -f docker/compose.yaml build dev
#   docker compose -f docker/compose.yaml --profile isaac-ros build isaac-ros

FROM osrf/ros:jazzy-desktop AS dev

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=jazzy
ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    clang-tidy \
    cmake \
    cppcheck \
    curl \
    g++-aarch64-linux-gnu \
    gcovr \
    git \
    glslang-tools \
    glslc \
    gnupg \
    lcov \
    libvulkan-dev \
    lsb-release \
    mesa-vulkan-drivers \
    ninja-build \
    pkg-config \
    pybind11-dev \
    python3-colcon-common-extensions \
    python3-dev \
    python3-numpy \
    python3-pip \
    python3-pytest \
    python3-scipy \
    python3-venv \
    python3-yaml \
    ros-jazzy-rmw-fastrtps-cpp \
    ros-jazzy-rosbag2-storage-sqlite3 \
    valgrind \
    vulkan-tools \
    vulkan-validationlayers \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv pip install --system --break-system-packages \
        coverage \
        lizard \
        mutmut \
        mypy \
        pytest-cov \
        radon \
        ruff

ARG MULL_VERSION=0.39.2
RUN apt-get update && apt-get install -y --no-install-recommends \
    clang-18 \
    && curl -fsSL "https://github.com/mull-project/mull/releases/download/${MULL_VERSION}/Mull-${MULL_VERSION}-ubuntu-amd64-24.04.deb" -o /tmp/mull.deb \
    && curl -fsSL "https://github.com/mull-project/mull/releases/download/${MULL_VERSION}/Mull-18-${MULL_VERSION}-LLVM-18.1.3-ubuntu-amd64-24.04.deb" -o /tmp/mull-18.deb \
    && apt-get install -y --no-install-recommends /tmp/mull.deb /tmp/mull-18.deb \
    && rm -f /tmp/mull.deb /tmp/mull-18.deb \
    && rm -rf /var/lib/apt/lists/*

RUN echo "source /opt/ros/jazzy/setup.bash" >> /etc/bash.bashrc

WORKDIR /workspace/vkrobo

CMD ["/bin/bash"]

# -----------------------------------------------------------------------------
# Optional A/B comparison target with official NVIDIA Isaac ROS release-4.6
# (ROS 2 Jazzy; pairs with Isaac Sim 6.2.0 and Linux driver 595+.)
# -----------------------------------------------------------------------------
FROM dev AS isaac-ros

ARG ISAAC_ROS_RELEASE=release-4.6
ARG CUDA_KEYRING_URL=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all
ENV PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:${PATH}"

RUN curl -fsSL "${CUDA_KEYRING_URL}" -o /tmp/cuda-keyring.deb \
    && dpkg -i /tmp/cuda-keyring.deb \
    && rm -f /tmp/cuda-keyring.deb \
    && curl -fsSL "https://repo.download.nvidia.com/jetson/jetson-ota-public.asc" \
        | gpg --dearmor -o /usr/share/keyrings/nvidia-jetson-ota.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/nvidia-jetson-ota.gpg] https://repo.download.nvidia.com/jetson/x86_64/noble r39.2 main" \
        > /etc/apt/sources.list.d/nvidia-jetson-apt-source.list \
    && curl -fsSL "https://isaac.download.nvidia.com/isaac-ros/repos.key" \
        | gpg --dearmor -o /usr/share/keyrings/nvidia-isaac-ros.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/nvidia-isaac-ros.gpg] https://isaac.download.nvidia.com/isaac-ros/${ISAAC_ROS_RELEASE} noble main" \
        > /etc/apt/sources.list.d/nvidia-isaac-ros.list \
    && apt-get update \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/vkrobo

CMD ["/bin/bash"]
