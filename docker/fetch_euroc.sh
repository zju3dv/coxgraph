#!/bin/bash
# Fetch EuRoC MAV MH_01_easy and MH_02_easy as rosbags into ${1:-./data}:
#   docker/fetch_euroc.sh /path/data [SEQ ...]
# -> /path/data/<SEQ>.bag with /imu0, /cam0/image_raw, /cam1/image_raw (official EuRoC topics)
#    and <SEQ>_gt.csv (state_groundtruth_estimate0) for docker/eval_ate.py.
# The bag links in the README (projects.asl.ethz.ch / robotics.ethz.ch) are gone; EuRoC now lives in
# the ETH Research Collection (DOI 10.3929/ethz-b-000690084) as one 12.7 GB machine_hall.zip.
# remote_zip.py pulls only the inner per-sequence ASL zip with HTTP range requests (MH_01 1.6 GB,
# MH_02 1.3 GB); asl_to_bag.py converts it to a bag inside the demo image (python rosbag + cv2).
set -e
OUT=$(realpath -m "${1:-data}"); shift || true
SEQS=${*:-MH_01_easy MH_02_easy}
URL=https://www.research-collection.ethz.ch/server/api/core/bitstreams/7b2419c1-62b5-4714-b7f8-485e5fe3e5fe/content
SIZE=12683729426
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE=${IMAGE:-osrr/zju3dv__coxgraph:demo}
mkdir -p "$OUT"
for S in $SEQS; do
  if [ -s "$OUT/$S.bag" ] && [ -s "$OUT/${S}_gt.csv" ]; then echo "already present: $OUT/$S.bag"; continue; fi
  python3 -I "$HERE/remote_zip.py" "$URL" $SIZE "machine_hall/$S/$S.zip" "$OUT/$S.zip.part"
  mkdir -p "$OUT/asl_$S"
  python3 -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$OUT/$S.zip.part" "$OUT/asl_$S"
  cp "$OUT/asl_$S/mav0/state_groundtruth_estimate0/data.csv" "$OUT/${S}_gt.csv"
  docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -u "$(id -u):$(id -g)" \
    -v "$OUT:/data" -v "$HERE:/tools:ro" "$IMAGE" python /tools/asl_to_bag.py "/data/asl_$S" "/data/$S.bag"
  rm -rf "$OUT/asl_$S" "$OUT/$S.zip.part"
done
ls -la "$OUT"
