---
venue: IROS
year: 2021
repo: zju3dv__coxgraph
url: https://github.com/zju3dv/coxgraph
commit: 31081bb
paper: "Coxgraph: Multi-Robot Collaborative, Globally Consistent, Online Dense Reconstruction System"
languages: C++
ros: ROS 1 Melodic
upstream_docker: none
replication_files: Dockerfile, docker/coxgraph.rosinstall, docker/patch_deps.sh, docker/run_demo.sh, docker/summarize.py, docker/bag_wait.py, docker/entrypoint.sh, docker/xterm, docker/fetch_euroc.sh, docker/remote_zip.py, docker/asl_to_bag.py, docker/eval_ate.py
base_image: ros:melodic-perception-bionic
gpu_required: "no"
data: downloaded EuRoC MAV MH_01_easy + MH_02_easy bags (2.5 + 2.2 GB; ASL zips range-extracted from the ETH Research Collection, reused from an earlier replication)
demo: upstream run_experiment_euroc.launch headless with 2 agents (MH_01 + MH_02 at 0.3x; VINS + SGBM stereo + voxblox/coxgraph client each, pose_graph_backend, coxgraph server), then get_final_global_mesh
run_command: docker build --progress=plain -t osrr/zju3dv__coxgraph:demo . && docker/fetch_euroc.sh <data> && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_coxgraph -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out osrr/zju3dv__coxgraph:demo
result: partial
result_detail: "2-robot EuRoC MH_01+MH_02 run end to end, 3 runs all PASS: 121/77/230 inter-robot map-fusion msgs, fused voxblox mesh 199k/17k/136k vertices, joint ATE with one transform 0.275/0.377/0.468 m; large run-to-run variance at 3 CPUs; paper's tables not compared"
fixes: SSH rosinstall -> HTTPS, all 32 deps pinned; Open3D 0.10 built from source (pip cmake 3.18, libc++-dev for -lc++); rosdep install for rospy_tutorials etc.; pcl_catkin (PCL 1.9.1 from source) dropped for system PCL 1.8; opencv3_catkin xfeatures2d requirement and aslam_cv2 SURF/FREAK pipeline removed (Ubuntu opencv_contrib lacks non-free); xterm launch-prefix replaced by pass-through script; Xvfb for Open3D visualizer; writable pose_graph_backend/logs for the non-root user
image_size: 4.4 GB
build_minutes: 40
work_minutes: 190
date: "2026-12-17"
---

## Summary

Coxgraph is a multi-robot dense mapping system for ROS Melodic, built on voxgraph, voxblox and
cblox. Each robot runs VINS-Mono and a voxblox TSDF client. Submaps go to a server as mesh
packs and are rebuilt as TSDF there. The server takes inter-robot loop closures from
pose_graph_backend and fuses the maps. The replication builds the whole stack from the
README in one ROS Melodic image: Open3D 0.10 and about 32 dependency repositories, with
`catkin build coxgraph vins_client_server pose_graph_backend image_undistort`. It runs the
authors' own `run_experiment_euroc.launch` headless with 2 agents (EuRoC MH_01_easy and
MH_02_easy), as in the README.

I ran the full pipeline three times, on CPU only with `--cpus=3`. Every run reached
`[demo] RESULT: PASS`: the server received inter-robot map-fusion messages, optimized the
joint pose graph, and wrote a fused global mesh and both optimized trajectories.

The best run had 121 fusion messages and a voxblox mesh of 199k vertices. Against the EuRoC
ground truth, one rigid transform for both robots gives an ATE RMSE of 0.275 m there, so the
two maps really were fused in a common frame. Quality varies a lot from run to run:

- Run 3: client 1 contributed only 11 trajectory poses, and the mesh had 17k vertices.
- Run 4: joint ATE 0.468 m, mesh 136k vertices.

Everything is processed in real time and the CPU is saturated, so this variance is expected.
I logged the result as **partial**, because the numbers in the paper's tables were not
compared.

## Repository

- Three catkin packages:
  - `coxgraph`: client and server nodes, plus `tsdf_recover_node`.
  - `coxgraph_mod`: an interface for other SLAM front ends.
  - `coxgraph_msgs`.
- `coxgraph_ssh.rosinstall` lists 32 dependencies. They are LXYYY forks of voxgraph, voxblox,
  cblox, vins_client_server, pose_graph_backend and aslam_cv2, plus ethz-asl catkin wrappers.
  All of them are cloned over SSH.
- Launch files for EuRoC (`launch/euroc/run_experiment_euroc.launch`) and for a firefly
  simulation. There are no tests and no Docker files.
- The README requires Ubuntu 18, ROS Melodic, OpenCV 3 and Open3D 0.10. It uses the EuRoC
  Machine Hall bags, whose ETH links are dead.

## Steps

1. **Dependencies.** The rosinstall uses `git@github.com:` URLs. I wrote
   `docker/coxgraph.rosinstall` with HTTPS URLs and every repository pinned to a commit. Repos
   with a branch in the rosinstall are pinned to the current head of that branch. The others
   are pinned to the last commit before the coxgraph HEAD date (2022-07-17). All forks still
   exist.
2. **Open3D 0.10** (`#include <Open3D/...>` layout) is built from source with
   `BUILD_GUI=OFF`.
   - pip `cmake==3.18.4` no longer exists; `3.18.4.post1` works.
   - The first link failed with `/usr/bin/ld: cannot find -lc++`: libOpen3D.so links libc++
     through the filament settings even without the GUI. Installing `libc++-dev` and
     `libc++abi-dev` fixed it.
3. **catkin build coxgraph** failed in cmake for node_evaluator (`Could not find
   ... rospy_tutorials`). I added `rosdep install --from-paths src`.
   - Next, `pcl_catkin` (the XiliangLi fork at 060ff52) began building PCL 1.9.1 from source,
     together with forked geometry2 and perception_pcl. That takes more than an hour with 3
     jobs, and only voxblox_ros needs it, through pcl_ros. I dropped it from the rosinstall
     and used the system `ros-melodic-pcl-ros` (PCL 1.8).
   - After that, all 22 packages for `coxgraph` built.
4. **Front end and back end.** opencv3_catkin (`feature/system_opencv`) failed with
   `Could NOT find OpenCV (missing: xfeatures2d) (found version "3.2.0")`. Ubuntu's
   `libopencv-contrib-dev` does not include the non-free xfeatures2d module.
   `docker/patch_deps.sh` removes that component from opencv3_catkin's find_package. It also
   takes aslam_cv2's `visual-pipeline-freak.cc` (SURF + FREAK, the only user of xfeatures2d)
   out of the build. The front end and back end use BRISK. After this, all 31 packages of
   `vins_client_server pose_graph_backend image_undistort` built. pose_graph_backend gave only
   warnings.
5. **Running headless.**
   - `coxgraph_server.launch` and `pose_graph_backend.launch` hard-code
     `launch-prefix="xterm -e"`. `docker/xterm` is a pass-through script.
   - `server.yaml` has `o3d_visualize: true`, which opens a GLFW window. `run_demo.sh` starts
     Xvfb for it.
   - Data: MH_01_easy and MH_02_easy bags made by the maplab RAL 2023 replication were
     mounted read-only. They have the official EuRoC topics /cam0/image_raw, /cam1/image_raw
     and /imu0. `docker/fetch_euroc.sh` (range extraction from the ETH Research Collection
     plus ASL-to-bag conversion, taken from that replication) recreates them.
6. **Run 1** used the non-root user. pose_graph_backend aborted with
   `boost::filesystem::create_directories: Permission denied: "/catkin_ws/src/pose_graph_backend/logs"`,
   because it logs into its package folder. That folder is now created and owned by
   `coxgraph` in the Dockerfile.
7. **Run 2** went through completely:
   - The server received 121 map-fusion messages and published intermediate global meshes.
     `get_final_global_mesh` saved the meshes and trajectories.
   - The summary script crashed because the image's `python` is Python 2 (`open(errors=)`).
     I fixed it with `io.open` and checked it on the run-2 outputs.
   - Runs 3 and 4, with the final image end to end, are below.
8. Every container ran with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void`. Builds used
   `catkin build -j3 -p1`, `MAKEFLAGS=-j3` and `cmake --build -j3`. No GPU was used. Build
   time from scratch is about 40 min: Open3D 10 min, wstool clone 8 min (pose_graph_backend
   is 157 MB), and catkin about 20 min.

## Result

Run 2 (`docker/summarize.py` output on the run directory) and `docker/eval_ate.py`:

```
[demo] map-fusion messages received by server: 121
[demo]   client 0 @ 1403636583.513555527 -> client 1
[demo]   client 1 @ 1403636861.401666641 -> client 0
[demo] log: I1217 09:21:43.777949   314 server_visualizer.cpp:54] Optimization finished, generating global mesh...
[demo] log: I1217 09:22:36.239140   314 server_visualizer.cpp:134] Global mesh generated, published and saved to /out
[demo] log: I1217 09:22:36.266867   314 coxgraph_server.cpp:134] Global mesh generated, map fusion process unpaused
[demo] global_mesh_o3d_client.ply: 145333 vertices, 566596 faces
[demo] global_mesh_voxblox.ply: 199323 vertices, 197549 faces
[demo] o3d_traj_0.ply: 1243 vertices, 0 faces
[demo] o3d_traj_1.ply: 1499 vertices, 0 faces
[demo] output file: opt_c0.txt (114318 bytes)
[demo] output file: opt_c1.txt (136971 bytes)
[demo] RESULT: PASS

[ate] client 0 (MH_01_easy): 1236 poses, own-alignment ATE RMSE 0.161 m
[ate] client 1 (MH_02_easy): 1496 poses, own-alignment ATE RMSE 0.181 m
[ate] joint alignment (one transform for both clients): ATE RMSE 0.275 m
```

Runs 3 and 4 used the final image. These are the `docker run` stdout excerpts, plus
`eval_ate.py`:

```
# run 3
[demo] map-fusion messages received by server: 77
[demo] global_mesh_o3d_client.ply: 11437 vertices, 32416 faces
[demo] global_mesh_voxblox.ply: 16954 vertices, 14483 faces
[demo] o3d_traj_0.ply: 258 vertices, 0 faces
[demo] o3d_traj_1.ply: 11 vertices, 0 faces
[demo] RESULT: PASS
[ate] client 0 (MH_01_easy): 255 poses, own-alignment ATE RMSE 0.111 m
[ate] client 1 (MH_02_easy): 11 poses, own-alignment ATE RMSE 0.010 m
[ate] joint alignment (one transform for both clients): ATE RMSE 0.377 m

# run 4
[demo] map-fusion messages received by server: 230
[demo] log: I1217 09:46:17.367859   317 server_visualizer.cpp:134] Global mesh generated, published and saved to /out
[demo] global_mesh_o3d_client.ply: 102296 vertices, 403988 faces
[demo] global_mesh_voxblox.ply: 136096 vertices, 136105 faces
[demo] o3d_traj_0.ply: 1027 vertices, 0 faces
[demo] o3d_traj_1.ply: 629 vertices, 0 faces
[demo] RESULT: PASS
[ate] client 0 (MH_01_easy): 1020 poses, own-alignment ATE RMSE 0.551 m
[ate] client 1 (MH_02_easy): 625 poses, own-alignment ATE RMSE 0.229 m
[ate] joint alignment (one transform for both clients): ATE RMSE 0.468 m
```

In run 3 many mesh packs were rejected with `Received submap with empty trajectory. Skipping
submap.` (92 against 24 in run 2), and only 19 submaps were created. Under CPU saturation the
VIO keyframe poses fall behind the submaps.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/zju3dv__coxgraph.git
cd zju3dv__coxgraph
docker build --progress=plain -t osrr/zju3dv__coxgraph:demo .      # ~40 min, 4.4 GB
docker/fetch_euroc.sh <data>      # MH_01_easy + MH_02_easy: 2.9 GB of ASL zips -> bags + gt csv
mkdir -p <out> && chmod 777 <out>
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_coxgraph \
  -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out osrr/zju3dv__coxgraph:demo   # ~12 min
python3 docker/eval_ate.py <out> <data>
```

Outputs in `<out>`:

- `global_mesh_voxblox.ply` and `global_mesh_o3d_client.ply`: the fused meshes.
- `o3d_traj_*.ply`, plus `opt_c0.txt` and `opt_c1.txt` (TUM-style trajectories in the mission
  frame).
- `roslaunch.log`.

## Limitations / notes

- Deviations from the authors' dependency set:
  - System PCL 1.8 is used instead of pcl_catkin's PCL 1.9.1 built from source.
  - aslam_cv2's SURF/FREAK pipeline is left out, because Ubuntu's OpenCV 3.2 contrib has no
    non-free xfeatures2d.
  - Neither change touches the code paths that this demo runs.
- The run uses 2 agents, as the README says. The upstream launch file also starts a third
  VINS and client stack for `MH_03_medium.bag1`, a path that does not exist. Its rosbag
  player dies at once, and the idle nodes do no harm. The demo passes a non-existent
  `bag_file2` in the same way.
- The paper's quantitative results (bandwidth, accuracy tables) were not reproduced number by
  number. The check here is that the full pipeline runs, plus the joint ATE. The joint ATE of
  0.275 m with a single alignment, against 0.16 and 0.18 m per robot, shows that the server
  put both maps in one consistent frame.
- Runs are not deterministic, because everything runs in real time at 0.3x on 3 CPUs (the
  container uses 300 % CPU). Fusion counts, mesh size and ATE vary a lot, and one of the three
  runs was degraded (see Result). On a machine with more cores, or with a lower rosbag rate
  set in the launch file, the runs are probably more stable. This was not tested.
- The three runs used bags that already existed on disk from an earlier replication, made by
  the same range-extraction code. When this PR was prepared, `docker/fetch_euroc.sh
  <data> MH_02_easy` was run end to end with the final image (1.3 GB download, about 18 min).
  The resulting bag has the same size, topics and message counts (3040 + 3040 images, 30400
  IMU) as the bag used in the runs, and `MH_02_easy_gt.csv` is byte-identical. MH_01_easy was
  not fetched again.

## Reviewer note (2026-12-17)

Partial is correct: the authors' 2-robot EuRoC MH_01+MH_02 experiment runs end to end, but no number from the paper's tables was compared, and with everything in real time on 3 CPUs the quality varies widely between runs (one of the three PASS runs was clearly degraded: 92 empty-trajectory submap skips, 11 poses from client 1, 17k-vertex mesh). The joint ATE (one rigid transform for both robots, 0.275-0.468 m) is our own metric. Verified in the source: `coxgraph_ssh.rosinstall` has 32 `git@` URLs; `coxgraph/launch/euroc/run_experiment_euroc.launch` starts a third robot whose `bag_file2` default is `/media/lxl/.../MH_03_medium.bag1` (author's disk and a `.bag1` suffix), so it dies at start upstream too; several launch files hard-code `xterm`. Deviations: system PCL 1.8 instead of pcl_catkin's 1.9.1, and aslam_cv2's SURF/FREAK left out because Ubuntu's OpenCV 3.2 has no non-free xfeatures2d (BRISK is used).
