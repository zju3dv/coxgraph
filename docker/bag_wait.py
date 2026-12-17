"""Print how many seconds to wait for bags played at a given rate: max duration / rate + 30."""
import sys

import rosbag


def duration(path):
    with rosbag.Bag(path) as bag:
        return bag.get_end_time() - bag.get_start_time()


rate = float(sys.argv[1])
print(int(max(duration(b) for b in sys.argv[2:]) / rate + 30))
