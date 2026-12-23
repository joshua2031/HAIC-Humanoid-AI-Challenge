"""Bounded ROS mission helpers; the organiser still owns the mission lifecycle."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image,CameraInfo
from std_msgs.msg import Empty, String

from mission_api import Mission
from custom.walking import CRUISE, follow_path
from custom.navigation import ArenaGrid
from custom.sensor_walk import READY_TOPIC, VELOCITY_TOPIC


def image_array(msg):
    dtype=np.dtype(('>' if msg.is_bigendian else '<')+'f4') if msg.encoding=='32FC1' else np.dtype('u1')
    channels=3 if msg.encoding in ('rgb8','bgr8') else 1
    if msg.encoding not in ('rgb8','bgr8','mono8','32FC1'):
        raise ValueError(f'Unsupported image encoding: {msg.encoding}')
    shape=(msg.height,msg.width,channels) if channels==3 else (msg.height,msg.width)
    strides=(msg.step,channels*dtype.itemsize,dtype.itemsize) if channels==3 else (msg.step,dtype.itemsize)
    array=np.ndarray(shape,dtype=dtype,buffer=msg.data,strides=strides).copy()
    return array[...,::-1].copy() if msg.encoding=='bgr8' else array


class AutonomousMission(Mission):
    def __init__(self):
        super().__init__()
        # Keep Mission.cmd_vel/stop, but never send velocity to the simulator's
        # state-based walker, even if the sensor node or its transport fails.
        self.destroy_publisher(self._cmd_vel_pub)
        self._cmd_vel_pub = self.create_publisher(self._Twist, VELOCITY_TOPIC, 1)
        self._gait_seen = None
        self.create_subscription(Empty, READY_TOPIC, self._on_gait, 1,
                                 callback_group=self._api_group)
        self._localization=None
        self._localization_wall=0.
        self._grid=ArenaGrid()
        self.course_only=False
        self.navigation_speed=CRUISE
        self.obstacle_half_width=.28
        self._image_stamps={}
        self._sensor_condition = threading.Condition()
        self._sensor_messages = {}
        self._sensor_topics = set()
        self.respawns = 0
        self.create_subscription(Empty, '/g1/respawned', self._on_respawn, 10,
                                 callback_group=self._api_group)
        self.create_subscription(String,'/haic/localization',self._on_localization,10,
                                 callback_group=self._api_group)

    def _on_respawn(self, _message):
        self.respawns += 1
        self._gait_seen = None
        self._localization = None
        self._localization_wall = 0.
        with self._sensor_condition:
            self._sensor_messages.clear()
            self._image_stamps.clear()

    def wait_for_restart(self, deadline):
        """Wait at rest for fresh, level sensor estimates after a public respawn."""
        self._grid.obstacles.clear()
        first = previous = None
        generation = self.respawns
        while time.monotonic() < deadline:
            if self.respawns != generation:
                generation = self.respawns
                first = previous = None
            self.stop()
            now = time.monotonic()
            data = self._localization or {}
            stamp = data.get('scan_time')
            if (self._gait_seen is not None and now-self._gait_seen < .4
                    and now-self._localization_wall < .38 and data.get('ready')
                    and stamp is not None and np.isfinite(stamp)
                    and np.linalg.norm(np.asarray(data['pose'][:2])-[16., 11.]) < .6
                    and np.linalg.norm(data.get('attitude_rp', [np.inf])) < .15):
                if first is None or not 0 <= stamp-previous <= .25:
                    first = stamp
                previous = stamp
                if stamp-first >= .19:
                    return True
            else:
                first = previous = None
            time.sleep(.04)
        data = self._localization or {}
        self.log(f"[restart] not ready: gait={self._gait_seen is not None}, "
                 f"pose={data.get('pose')}, tilt={data.get('attitude_rp')}, fit={data.get('fit_m')}")
        return False

    def _on_gait(self, _message):
        self._gait_seen = time.monotonic()

    def latest(self, topic, message_type, timeout=5.):
        """Cache public sensor messages on this mission's own ROS node."""
        with self._sensor_condition:
            if topic not in self._sensor_topics:
                def remember(message):
                    with self._sensor_condition:
                        self._sensor_messages[topic] = message
                        self._sensor_condition.notify_all()

                self.create_subscription(message_type, topic, remember, qos_profile_sensor_data,
                                         callback_group=self._api_group)
                self._sensor_topics.add(topic)
            self._sensor_condition.wait_for(lambda: topic in self._sensor_messages, timeout)
            return self._sensor_messages.get(topic)

    def _on_localization(self,msg):
        try:
            data=json.loads(msg.data)
            if not np.isfinite(data['pose']).all():return
            self._localization=data
            self._localization_wall=time.monotonic()
        except (ValueError,KeyError,TypeError):
            return

    def position(self):
        data=self._localization
        if not data or not data.get('ready') or time.monotonic()-self._localization_wall>1.5:
            return None
        return tuple(data['pose'])

    def begin(self,index):
        self.begin_mission(index)
        deadline=time.monotonic()+20.
        while time.monotonic() < deadline:
            if self.position() is not None and self._gait_seen is not None and time.monotonic()-self._gait_seen < .5:
                return
            self.stop()
            time.sleep(.1)
        if self._gait_seen is None or time.monotonic()-self._gait_seen >= .5:
            raise TimeoutError('Sensor gait unavailable. Check /imu, /joint_states and custom/gait_node.py')
        raise TimeoutError('LiDAR localization unavailable; check custom/bringup.launch.py and /haic/localization')

    def image(self,topic='/camera/color/image_raw',timeout=5.):
        msg=self.latest(topic,Image,timeout=timeout)
        if msg is None:return None
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        now=time.monotonic()
        old=self._image_stamps.get(topic)
        if old is None or old[0]!=stamp:
            self._image_stamps[topic]=(stamp,now)
        elif now-old[1]>1.5:
            return None
        from rosgraph_msgs.msg import Clock
        clock=self.latest('/clock',Clock,timeout=.2)
        if clock is not None:
            sim=clock.clock.sec+clock.clock.nanosec*1e-9
            if sim-stamp>1.5 or stamp-sim>.25:return None
        array=image_array(msg)
        debug=os.environ.get('HAIC_DIAGNOSTICS_DIR')
        if debug and topic.startswith('/panda/') and array.ndim==3:
            from PIL import Image as PILImage
            directory=Path(debug);directory.mkdir(parents=True,exist_ok=True)
            PILImage.fromarray(array).save(directory/(topic.strip('/').replace('/','_')+'.png'))
        return array

    def depth(self,timeout=5.):
        return self.image('/camera/depth/image_raw',timeout)

    def camera_info(self):
        return self.latest('/camera/camera_info',CameraInfo,timeout=5.)

    def drive(self,vx,vy,wz,duration):
        deadline=time.monotonic()+max(0.,min(float(duration),10.))
        try:
            while time.monotonic()<deadline:
                if self.position() is None:raise TimeoutError('Localization lost during drive')
                self.cmd_vel(vx,vy,wz);time.sleep(.05)
        finally:
            self.stop()

    def navigate(self,x,y,yaw=None,timeout=120.,tolerance=.12):
        self.log(f'[navigation] target ({x:.2f},{y:.2f})'+('' if yaw is None else f' yaw={yaw:.2f}'))
        goal=np.array([x,y],float)
        try:
            return follow_path(self, goal, yaw, timeout, tolerance, time)
        finally:
            self.stop()

    def fail(self,reason):
        self.stop()
        result=self.result(error=str(reason))
        result.status='fail';result.detail=str(reason)
        return result
