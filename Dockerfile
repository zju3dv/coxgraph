# Coxgraph (IROS 2021) -- multi-robot collaborative dense reconstruction, ROS Melodic.
#
# Build (about 40 min with 3 jobs; compiles Open3D 0.10, ceres and the catkin workspace):
#   docker build --progress=plain -t osrr/zju3dv__coxgraph:demo .
#
# Headless demo = upstream run_experiment_euroc.launch with two agents (EuRoC MH_01_easy and
# MH_02_easy at 0.3x: VINS + dense stereo + voxblox client each, pose_graph_backend, coxgraph
# server), then get_final_global_mesh; about 12 min, prints "[demo] RESULT: PASS|FAIL":
#   docker/fetch_euroc.sh <data>     # 2.9 GB ASL zips range-extracted -> bags + gt csv
#   docker run --rm --cpus=3 -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out \
#       osrr/zju3dv__coxgraph:demo
#   python3 docker/eval_ate.py <out> <data>    # ATE of the fused trajectories (host, numpy)
# (<out> must be writable by uid 1000, the image's non-root user.)
#
# Interactive shell with the sourced workspace:
#   docker run --rm -it osrr/zju3dv__coxgraph:demo bash
#
# Upstream README steps reproduced here: ROS Melodic + catkin tools, wstool merge of
# coxgraph_ssh.rosinstall (HTTPS + pinned copy in docker/coxgraph.rosinstall),
# Open3D 0.10, `catkin build coxgraph vins_client_server pose_graph_backend image_undistort`.

FROM ros:melodic-perception-bionic

ENV DEBIAN_FRONTEND=noninteractive \
    MAKEFLAGS=-j3 \
    WS=/catkin_ws

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git wget curl ca-certificates autoconf automake libtool \
        python-catkin-tools python-wstool python-pip python3-pip \
        libgoogle-glog-dev libgflags-dev libprotobuf-dev protobuf-compiler \
        libsuitesparse-dev libatlas-base-dev liblapack-dev libblas-dev \
        libyaml-cpp-dev libeigen3-dev libnlopt-dev \
        libglu1-mesa-dev libgl1-mesa-dev xorg-dev libpng-dev libjpeg-dev \
        xvfb ros-melodic-tf-conversions ros-melodic-eigen-conversions \
        ros-melodic-interactive-markers ros-melodic-cv-bridge \
        ros-melodic-image-transport ros-melodic-rviz \
    && rm -rf /var/lib/apt/lists/*

# Open3D 0.10 (C++ only; header layout <Open3D/...> used by coxgraph). Needs CMake >= 3.12,
# and libOpen3D.so links -lc++ (filament settings) even with BUILD_GUI=OFF.
RUN apt-get update && apt-get install -y --no-install-recommends libc++-dev libc++abi-dev \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir "cmake==3.18.4.post1" \
    && git clone --recursive --depth 1 --branch v0.10.0 https://github.com/isl-org/Open3D.git /opt/open3d-src \
    && cmake -S /opt/open3d-src -B /opt/open3d-src/build -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON -DBUILD_PYTHON_MODULE=OFF -DBUILD_GUI=OFF \
        -DBUILD_EXAMPLES=OFF -DBUILD_UNIT_TESTS=OFF -DBUILD_CUDA_MODULE=OFF \
        -DGLIBCXX_USE_CXX11_ABI=ON -DWITH_OPENMP=ON \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
    && cmake --build /opt/open3d-src/build -j3 \
    && cmake --install /opt/open3d-src/build \
    && rm -rf /opt/open3d-src && python3 -m pip uninstall -y cmake && ldconfig

# Catkin workspace with the pinned dependency set.
COPY docker/coxgraph.rosinstall /tmp/coxgraph.rosinstall
RUN mkdir -p $WS/src && cd $WS \
    && catkin init && catkin config --extend /opt/ros/melodic --merge-devel \
    && catkin config -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 \
    && cd src && wstool init && wstool merge -y /tmp/coxgraph.rosinstall && wstool update -j3

# System dependencies declared by the cloned packages (rospy_tutorials, ...).
RUN apt-get update && rosdep update --include-eol-distros --rosdistro melodic \
    && rosdep install --from-paths $WS/src --ignore-src -r -y --rosdistro melodic \
    && rm -rf /var/lib/apt/lists/*

COPY coxgraph $WS/src/coxgraph/coxgraph
COPY coxgraph_mod $WS/src/coxgraph/coxgraph_mod
COPY coxgraph_msgs $WS/src/coxgraph/coxgraph_msgs
RUN cd $WS && catkin build -j3 -p1 --no-status coxgraph
# Front end (vins_client_server) and back end (pose_graph_backend): see docker/patch_deps.sh.
COPY docker/patch_deps.sh /tmp/patch_deps.sh
RUN apt-get update && apt-get install -y --no-install-recommends libopencv-contrib-dev \
    && rm -rf /var/lib/apt/lists/* && /tmp/patch_deps.sh $WS/src
RUN cd $WS && catkin build -j3 -p1 --no-status vins_client_server pose_graph_backend image_undistort

COPY . $WS/src/coxgraph
COPY docker/xterm /usr/local/bin/xterm
# pose_graph_backend writes its logs to <package>/logs/<date>.
RUN useradd -m -u 1000 coxgraph \
    && mkdir -p $WS/src/pose_graph_backend/logs && chown coxgraph $WS/src/pose_graph_backend/logs
USER coxgraph
WORKDIR /home/coxgraph
ENTRYPOINT ["/catkin_ws/src/coxgraph/docker/entrypoint.sh"]
CMD ["/catkin_ws/src/coxgraph/docker/run_demo.sh"]
