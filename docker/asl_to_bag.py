#!/usr/bin/env python
# Convert a EuRoC MAV sequence in ASL format (<seq>/mav0/{cam0,cam1,imu0}) to a rosbag with the
# topics of the official EuRoC bags: /cam0/image_raw, /cam1/image_raw (mono8 sensor_msgs/Image)
# and /imu0 (sensor_msgs/Imu). Usage: asl_to_bag.py <seq_dir> <out.bag>
import csv, os, sys
import cv2
import rosbag, rospy
from sensor_msgs.msg import Image, Imu

seq, out = sys.argv[1], sys.argv[2]
mav = os.path.join(seq, 'mav0')

def stamp(ns):
    ns = int(ns)
    return rospy.Time(ns // 1000000000, ns % 1000000000)

def rows(path):
    with open(path) as f:
        for r in csv.reader(f):
            if r and not r[0].startswith('#'):
                yield r

bag = rosbag.Bag(out + '.part', 'w')
n_imu = 0
for r in rows(os.path.join(mav, 'imu0', 'data.csv')):
    m = Imu()
    m.header.stamp = stamp(r[0]); m.header.frame_id = 'imu4'
    m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, r[1:4])
    m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, r[4:7])
    m.orientation_covariance[0] = -1
    bag.write('/imu0', m, m.header.stamp); n_imu += 1
n_img = 0
for cam in ('cam0', 'cam1'):
    for r in rows(os.path.join(mav, cam, 'data.csv')):
        img = cv2.imread(os.path.join(mav, cam, 'data', r[1].strip()), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        m = Image()
        m.header.stamp = stamp(r[0]); m.header.frame_id = cam
        m.height, m.width = img.shape; m.encoding = 'mono8'; m.step = img.shape[1]
        m.data = img.tobytes()
        bag.write('/%s/image_raw' % cam, m, m.header.stamp); n_img += 1
bag.close()
os.rename(out + '.part', out)
print('[asl_to_bag] %s: %d imu, %d images -> %s' % (seq, n_imu, n_img, out))
