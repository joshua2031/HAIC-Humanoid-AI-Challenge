#!/usr/bin/env python3
"""Sensor-only planar localisation with IMU levelling and LiDAR registration.

The public start pose seeds localization at startup and after each respawn.
Raw simulator IMUs have no orientation, so integrate gyro and fuse
accelerometer gravity. No simulator import, ground-truth odometry or scenario IO.
"""
from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['ROS_LOCALHOST_ONLY'] = os.environ.get('HAIC_LOCALHOST_ONLY', '1')

import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped, Twist
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformListener, TransformBroadcaster

from custom.geometry import cloud_xyz, rotation2, transform2, wrap,nearest_segments
from custom.navigation import register_scan
from custom.sensor_walk import VELOCITY_TOPIC


class Localizer(Node):
    def __init__(self):
        super().__init__('haic_localization')
        self.pose = np.array([16., 11., 0.])
        self.roll = self.pitch = 0.
        self.imu_time = None
        self.last_scan_time = None
        self.last_scan_wall = 0.
        self.seed_seq = 0
        self.gyro_yaw = 0.
        self.last_gyro_yaw = 0.
        self.previous = None
        self.cloud = None
        self.processed_stamp = None
        self.velocity = np.zeros(3)
        self.command_wall = 0.
        self.tf = Buffer()
        self.listener = TransformListener(self.tf,self)
        self.broadcaster = TransformBroadcaster(self)
        self.publisher = self.create_publisher(String,'/haic/localization',10)
        self.create_subscription(Empty,'/g1/respawned',self.on_respawn,10)
        self.create_subscription(Imu,'/imu',self.on_imu,qos_profile_sensor_data)
        self.create_subscription(PointCloud2,'/lidar/points',self.on_cloud,qos_profile_sensor_data)
        self.create_subscription(Twist, VELOCITY_TOPIC, self.on_command, 1)
        self.create_timer(.08,self.update)
        self.get_logger().info('LiDAR/IMU localizer started at public launch pose (16,11,0)')

    def on_respawn(self, _message):
        self.seed_seq += 1
        self.pose[:] = 16., 11., 0.
        # A fall can leave a full turn in the integrated angles. A wrapped
        # accelerometer correction alone cannot remove that turn.
        self.roll = self.pitch = 0.
        self.imu_time = self.processed_stamp = None
        self.gyro_yaw = self.last_gyro_yaw = 0.
        self.command_wall = 0.
        self.previous = None
        self.cloud = None
        self.last_scan_time = None
        self.last_scan_wall = 0.
        self.velocity[:] = 0.
        self.get_logger().info('Pose seed from public respawn: (16.00, 11.00)')

    def on_imu(self,msg):
        stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        dt = 0. if self.imu_time is None else np.clip(stamp-self.imu_time,0.,.05)
        self.imu_time = stamp
        g = msg.angular_velocity
        self.roll += g.x*dt
        self.pitch += g.y*dt
        # Euler ZYX yaw derivative, not simply gyro.z when pelvis leans.
        self.gyro_yaw += (math.sin(self.roll)*g.y+math.cos(self.roll)*g.z)/max(.4,math.cos(self.pitch))*dt
        a = np.array([msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z])
        norm = np.linalg.norm(a)
        if 7.5 < norm < 12.:
            roll = math.atan2(a[1],a[2])
            pitch = math.atan2(-a[0],math.hypot(a[1],a[2]))
            gain = min(.04,float(dt)*1.5) if dt else 1.
            self.roll += gain*wrap(roll-self.roll)
            self.pitch += gain*wrap(pitch-self.pitch)

    def on_cloud(self,msg):
        self.cloud = msg

    def on_command(self,msg):
        self.velocity[:] = msg.linear.x,msg.linear.y,msg.angular.z
        self.command_wall = time.monotonic()

    def update(self):
        msg = self.cloud
        if msg is None:
            return
        stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if stamp == self.processed_stamp:
            return
        try:
            t = self.tf.lookup_transform('pelvis',msg.header.frame_id,Time()).transform
        except Exception:
            return  # never manufacture a sensor extrinsic when TF is missing
        try:
            points = cloud_xyz(msg)
        except (ValueError,TypeError,BufferError):
            self.get_logger().warning('Malformed LiDAR buffer ignored')
            return
        q=t.rotation; tr=t.translation
        sensor_r = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
        level = Rotation.from_euler('xyz',[self.roll,self.pitch,0.]).as_matrix()
        points = (points@sensor_r.T+np.array([tr.x,tr.y,tr.z]))@level.T
        r = np.linalg.norm(points[:,:2],axis=1)
        # Pelvis nominal height is .79 m; remove floor/self before 2D registration.
        stable = points[(points[:,2]>.25)&(points[:,2]<1.65)&(r>.65)&(r<16.),:2]
        obstacles = points[(points[:,2]>-.53)&(points[:,2]<.95)&(r>.60)&(r<7.),:2]
        if len(stable) < 30:
            return
        predicted = self.pose.copy()
        if self.last_scan_time is not None:
            dt = min(.4,max(0.,stamp-self.last_scan_time))
            if time.monotonic()-self.command_wall < .5:
                predicted[:2] += rotation2(predicted[2])@self.velocity[:2]*dt
            predicted[2] += self.gyro_yaw-self.last_gyro_yaw
        pose, error = register_scan(stable,predicted,self.previous)
        if np.linalg.norm(pose[:2]-predicted[:2]) > .65 or abs(wrap(pose[2]-predicted[2]))>.35:
            return
        self.pose = pose
        self.previous = transform2(stable[::max(1,len(stable)//2000)],pose)
        self.last_scan_time = stamp
        self.last_gyro_yaw = self.gyro_yaw
        self.last_scan_wall = time.monotonic()
        self.processed_stamp = stamp
        global_obs = transform2(obstacles,pose)
        if len(global_obs):
            # The prior already contains wall thickness and footprint inflation.
            # Do not inflate a second, slightly displaced LiDAR copy of a wall.
            _,wall_distance=nearest_segments(global_obs)
            global_obs=global_obs[wall_distance>.16]
        if len(global_obs):
            _,ids=np.unique(np.floor(global_obs/.10).astype(int),axis=0,return_index=True)
            global_obs=global_obs[ids]
        t=TransformStamped()
        t.header.stamp=msg.header.stamp
        t.header.frame_id='map'; t.child_frame_id='pelvis'
        t.transform.translation.x=float(pose[0]);t.transform.translation.y=float(pose[1])
        t.transform.translation.z=.79
        quat=Rotation.from_euler('xyz',[self.roll,self.pitch,pose[2]]).as_quat()
        t.transform.rotation.x,t.transform.rotation.y,t.transform.rotation.z,t.transform.rotation.w=map(float,quat)
        self.broadcaster.sendTransform(t)
        payload={'pose':pose.tolist(),'fit_m':error if math.isfinite(error) else None,'scan_time':stamp,
                   'seed_seq':self.seed_seq,'ready':bool(error<.20),
                 'attitude_rp':[float(self.roll),float(self.pitch)],
                 'obstacles':global_obs[::max(1,len(global_obs)//500)].tolist()}
        self.publisher.publish(String(data=json.dumps(payload,allow_nan=False)))


def main():
    from rclpy.executors import ExternalShutdownException
    rclpy.init()
    node=Localizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # main.py and ros2 launch can both forward SIGINT during teardown.
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':
    main()
