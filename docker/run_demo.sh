#!/bin/bash
# Headless Coxgraph demo: the upstream 2-agent EuRoC experiment (run_experiment_euroc.launch)
# with MH_01_easy (agent 0) and MH_02_easy (agent 1). Each agent runs VINS (feature tracker,
# estimator, pose graph), SGBM dense stereo and a voxblox TSDF client whose submaps are sent to
# the server as mesh packs and recovered to TSDF (tsdf_recover_node). pose_graph_backend detects
# inter-robot loop closures and sends map-fusion messages to the coxgraph server, which aligns
# the client maps. At the end the server's get_final_global_mesh service writes the fused
# global mesh and per-client trajectories.
#
# Environment:
#   DATA_DIR    folder with MH_01_easy.bag and MH_02_easy.bag  (default /data)
#   OUT_DIR     output folder                                   (default: a new temp dir)
#   PLAY_TIME   seconds to wait for the bags before asking for the global mesh
#               (default: longest bag duration / 0.3 + 30)
set -u
DATA_DIR=${DATA_DIR:-/data}
OUT_DIR=${OUT_DIR:-$(mktemp -d)}
PLAY_SPEED=0.3  # hard-coded in run_experiment_euroc.launch
BAG0=${BAG0:-$DATA_DIR/MH_01_easy.bag}
BAG1=${BAG1:-$DATA_DIR/MH_02_easy.bag}
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/roslaunch.log"
HERE="$(cd "$(dirname "$0")" && pwd)"

for b in "$BAG0" "$BAG1"; do
  if [ ! -s "$b" ]; then
    echo "[demo] missing bag $b (see docker/fetch_euroc.sh)"; echo "[demo] RESULT: FAIL"; exit 1
  fi
done

if [ -z "${PLAY_TIME:-}" ]; then
  PLAY_TIME=$(python "$HERE/bag_wait.py" "$PLAY_SPEED" "$BAG0" "$BAG1")
fi
echo "[demo] bags: $BAG0 $BAG1  speed=$PLAY_SPEED  wait=${PLAY_TIME}s  out=$OUT_DIR"

# The server's Open3D visualizer opens a GLFW window: give it a virtual display.
Xvfb :99 -screen 0 1280x1024x24 >/dev/null 2>&1 &
XVFB_PID=$!
export DISPLAY=:99

roslaunch coxgraph run_experiment_euroc.launch \
  bag_file0:="$BAG0" bag_file1:="$BAG1" bag_file2:="$DATA_DIR/no_third_agent.bag" \
  > "$LOG" 2>&1 &
LAUNCH_PID=$!

# rosbag play waits 10 s (-d 10) after start; sleep for the whole sequence.
sleep "$PLAY_TIME"

echo "[demo] requesting final global mesh"
timeout 600 rosservice call /coxgraph/coxgraph_server_node/get_final_global_mesh \
  "file_path: '$OUT_DIR'" 2>&1 | tee "$OUT_DIR/service.txt"
sleep 5

kill -INT "$LAUNCH_PID" 2>/dev/null
for _ in $(seq 1 30); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 1; done
kill -9 "$LAUNCH_PID" 2>/dev/null
kill "$XVFB_PID" 2>/dev/null

echo "[demo] ---- summary ----"
exec python "$HERE/summarize.py" "$OUT_DIR" "$LOG"
