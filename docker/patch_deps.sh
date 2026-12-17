#!/bin/bash
# Patches applied to cloned dependencies (not to coxgraph itself) so that they build against
# Ubuntu 18.04's OpenCV 3.2. Debian/Ubuntu ship opencv_contrib without xfeatures2d (SURF/FREAK
# are non-free), so:
#  - opencv3_catkin (feature/system_opencv) no longer requires the xfeatures2d component;
#  - aslam_cv2's optional SURF+FREAK visual pipeline (visual-pipeline-freak.cc, the only user of
#    xfeatures2d) is left out of the build. Coxgraph's front/back end use BRISK.
set -e
SRC=${1:-/catkin_ws/src}
sed -i 's/ xfeatures2d / /' "$SRC/opencv3_catkin/CMakeLists.txt"
sed -i '/visual-pipeline-freak/d' "$SRC/aslam_cv2/aslam_cv_pipeline/CMakeLists.txt"
grep -n "find_package(OpenCV" "$SRC/opencv3_catkin/CMakeLists.txt"
