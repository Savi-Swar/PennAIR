FROM ros:humble-ros-base
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3-pip python3-colcon-common-extensions \
    ros-humble-cv-bridge ros-humble-image-transport \
    ros-humble-visualization-msgs ros-humble-geometry-msgs \
    ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# Pin to NumPy 1.x for cv_bridge ABI; use an OpenCV that supports NumPy 1.x
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir 'numpy<2' 'opencv-python-headless<4.10'

WORKDIR /ws
RUN mkdir -p src
COPY . /ws/src/pennair_detect_ros

SHELL ["/bin/bash", "-lc"]
RUN source /opt/ros/humble/setup.bash && colcon build --symlink-install

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
