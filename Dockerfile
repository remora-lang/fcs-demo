# syntax=docker/dockerfile:1
#
# Robotics / UAV development image:
#   Ubuntu 24.04 (Noble) + ROS 2 Jazzy + Gazebo Harmonic + PX4 Autopilot (SITL)
#   + Micro XRCE-DDS Agent (PX4 <-> ROS 2 bridge) + OpenCV
#
# Build:
#   docker build -t fcs-demo .
#
# Run (Linux host with X11 for the Gazebo GUI):
#   xhost +local:docker
#   docker run -it --rm --net=host --ipc=host \
#     -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
#     --device /dev/dri fcs-demo
#
# Inside the container:
#   cd ~/PX4-Autopilot && make px4_sitl gz_x500     # PX4 SITL + Gazebo
#   MicroXRCEAgent udp4 -p 8888                      # in a 2nd shell: ROS 2 bridge
#   ros2 topic list                                  # in a 3rd shell: /fmu/... topics

FROM ubuntu:24.04

ARG ROS_DISTRO=jazzy
ARG PX4_VERSION=v1.16.0
ARG PX4_MSGS_BRANCH=release/1.16
ARG XRCE_AGENT_VERSION=v2.4.3
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    TZ=Etc/UTC \
    ROS_DISTRO=${ROS_DISTRO} \
    OPENSSL_FORCE_FIPS_MODE=0 \
    GIT_SSL_NO_VERIFY=1

SHELL ["/bin/bash", "-o", "pipefail", "-c"]


RUN mkdir -p /etc/sudoers.d && echo 'Defaults env_keep += "OPENSSL_FORCE_FIPS_MODE GIT_SSL_NO_VERIFY"' > /etc/sudoers.d/fips-env && \
    chmod 0440 /etc/sudoers.d/fips-env

# ---------------------------------------------------------------------------
# Base system tools + locale
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        locales tzdata sudo ca-certificates curl wget gnupg lsb-release \
        software-properties-common git build-essential cmake ninja-build \
        pkg-config python3 python3-pip python3-venv python3-dev \
        nano vim less bash-completion iputils-ping net-tools \
    && locale-gen en_US en_US.UTF-8 \
    && update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

RUN echo "random_file = /dev/urandom" >> /etc/wgetrc && \
    echo "check_certificate = off" >> /etc/wgetrc && \
    echo "insecure" >> /etc/curlrc && \
    git config --system http.sslVerify false

# ---------------------------------------------------------------------------
# ROS 2 Jazzy (desktop) + dev tools + OpenCV + Gazebo bridge
# ---------------------------------------------------------------------------
RUN add-apt-repository universe \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
         -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" \
         > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-desktop \
        ros-dev-tools \
        python3-colcon-common-extensions \
        python3-rosdep \
        # OpenCV (C++ + Python) and ROS image integration
        libopencv-dev \
        python3-opencv \
        ros-${ROS_DISTRO}-cv-bridge \
        ros-${ROS_DISTRO}-vision-opencv \
        ros-${ROS_DISTRO}-image-transport \
        ros-${ROS_DISTRO}-image-transport-plugins \
        # ROS 2 <-> Gazebo Harmonic bridge (also pulls in Gazebo Harmonic)
        ros-${ROS_DISTRO}-ros-gz \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Gazebo Harmonic (standalone, from OSRF repo — used by PX4 SITL)
# ---------------------------------------------------------------------------
RUN curl -sSL https://packages.osrfoundation.org/gazebo.gpg \
         -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) trusted=yes signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
         > /etc/apt/sources.list.d/gazebo-stable.list \
    && apt-get update && apt-get install -y --no-install-recommends gz-harmonic \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Micro XRCE-DDS Agent (bridges PX4 uORB topics to ROS 2)
# ---------------------------------------------------------------------------
RUN git clone --depth 1 -b ${XRCE_AGENT_VERSION} \
        https://github.com/eProsima/Micro-XRCE-DDS-Agent.git /tmp/xrce-agent \
    && cmake -S /tmp/xrce-agent -B /tmp/xrce-agent/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /tmp/xrce-agent/build -j"$(nproc)" \
    && cmake --install /tmp/xrce-agent/build \
    && ldconfig /usr/local/lib/ \
    && rm -rf /tmp/xrce-agent

# ---------------------------------------------------------------------------
# Non-root user (Ubuntu 24.04 ships a default 'ubuntu' user at UID 1000)
# ---------------------------------------------------------------------------
RUN if id -u ubuntu >/dev/null 2>&1; then userdel -r ubuntu; fi \
    && groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
    && usermod -aG dialout,video,plugdev ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && rosdep init

USER ${USERNAME}
WORKDIR /home/${USERNAME}

RUN rosdep update --rosdistro ${ROS_DISTRO}

# ---------------------------------------------------------------------------
# PX4 Autopilot: toolchain deps (SITL only, no NuttX ARM toolchain) + SITL build
# ---------------------------------------------------------------------------
RUN git clone --recursive --depth 1 --shallow-submodules -b ${PX4_VERSION} \
        https://github.com/PX4/PX4-Autopilot.git \
    # NuttX is only needed for flight-controller hardware builds. Its shallow
    # submodule has no nuttx-X.Y.Z tags, which crashes px_update_git_header.py
    # (IndexError) during SITL builds, so drop it.
    && git -C PX4-Autopilot submodule deinit -f platforms/nuttx/NuttX/nuttx platforms/nuttx/NuttX/apps \
    && sudo apt-get update \
    # Keep pip from pulling NumPy 2.x into ~/.local: Ubuntu's python3-opencv,
    # cv_bridge and scipy are built against NumPy 1.x and fail to import with 2.x.
    && echo 'numpy<2' > /tmp/pip-constraints.txt \
    && PIP_CONSTRAINT=/tmp/pip-constraints.txt bash PX4-Autopilot/Tools/setup/ubuntu.sh --no-nuttx \
    && sudo rm -rf /var/lib/apt/lists/* \
    && cd PX4-Autopilot && make px4_sitl

# ---------------------------------------------------------------------------
# ROS 2 workspace with PX4 message definitions + examples
# ---------------------------------------------------------------------------
RUN mkdir -p ros2_ws/src && cd ros2_ws/src \
    && git clone --depth 1 -b ${PX4_MSGS_BRANCH} https://github.com/PX4/px4_msgs.git \
    && git clone --depth 1 https://github.com/PX4/px4_ros_com.git \
    && cd .. \
    && source /opt/ros/${ROS_DISTRO}/setup.bash \
    && colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

# ---------------------------------------------------------------------------
# Shell environment
# ---------------------------------------------------------------------------
RUN { \
      echo "source /opt/ros/${ROS_DISTRO}/setup.bash"; \
      echo "source ~/ros2_ws/install/setup.bash"; \
      echo "export GZ_VERSION=harmonic"; \
      echo "export PATH=\$HOME/.local/bin:\$PATH"; \
    } >> ~/.bashrc

# Sanity check that everything is importable / on PATH
RUN source /opt/ros/${ROS_DISTRO}/setup.bash \
    && python3 -c "import cv2; print('OpenCV', cv2.__version__)" \
    && gz sim --versions \
    && which MicroXRCEAgent \
    && test -x ~/PX4-Autopilot/build/px4_sitl_default/bin/px4

CMD ["bash"]
