#!/usr/bin/python3
# -*- coding:utf-8 -*-
import math
import threading
import numpy as np
import rospy
from std_srvs.srv import Trigger
from tf.transformations import quaternion_from_euler
from ib2_msgs.msg import CtlCommandActionGoal
from platform_msgs.msg import (
    UserNodeStatus,
    UserLogic,
)
from platform_msgs.srv import (
    StopProcessingUserNode,
    StopProcessingUserNodeResponse
)
from sensor_msgs.msg import (
    Image,
)
from std_msgs.msg import (
    Time,
)


def tri(x, a, b, c):
    """三角形メンバーシップ関数"""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def fuzzy_obstacle_avoidance(danger: float):
    """
    入力:
      danger: [0.0, 1.0]（0=変化少ない/安全, 1=急激な変化/接近リスク高）
    出力:
      yaw_offset_deg: 回避ヨー角オフセット [deg]（0〜35 deg 程度）
      reach_scale: 目標X到達スケール [0.2, 1.0]（危険度が高いほど手前で止める/抑える）
    """
    danger = float(np.clip(danger, 0.0, 1.0))

    # 1. ファジィ化
    low = tri(danger, 0.0, 0.0, 0.45)
    med = tri(danger, 0.25, 0.55, 0.85)
    high = tri(danger, 0.65, 1.0, 1.0)

    # 2. ヨー角オフセット（0〜35 deg）の推論
    xs_yaw = np.linspace(0.0, 35.0, 101)
    yaw_small = np.array([tri(x, 0.0, 0.0, 12.0) for x in xs_yaw])
    yaw_med = np.array([tri(x, 8.0, 18.0, 28.0) for x in xs_yaw])
    yaw_large = np.array([tri(x, 20.0, 32.0, 35.0) for x in xs_yaw])

    agg_yaw = np.maximum.reduce([
        np.minimum(low, yaw_small),
        np.minimum(med, yaw_med),
        np.minimum(high, yaw_large),
    ])
    yaw_offset_deg = float(np.sum(xs_yaw * agg_yaw) / np.sum(agg_yaw)) if np.sum(agg_yaw) > 0 else 0.0

    # 3. 前進スケール（0.2〜1.0）の推論
    xs_reach = np.linspace(0.2, 1.0, 101)
    reach_cautious = np.array([tri(x, 0.2, 0.25, 0.55) for x in xs_reach])
    reach_moderate = np.array([tri(x, 0.4, 0.65, 0.85) for x in xs_reach])
    reach_full = np.array([tri(x, 0.75, 1.0, 1.0) for x in xs_reach])

    agg_reach = np.maximum.reduce([
        np.minimum(low, reach_full),
        np.minimum(med, reach_moderate),
        np.minimum(high, reach_cautious),
    ])
    reach_scale = float(np.sum(xs_reach * agg_reach) / np.sum(agg_reach)) if np.sum(agg_reach) > 0 else 0.2

    return yaw_offset_deg, reach_scale


class UserTemplate:

    MAX_MSG_SIZE = 800
    MODE_MOVE_ABS = 40

    def __init__(self):
        rospy.init_node('subscribe_camera_images')

        self.__current_logic = None
        self.__logic_in_progress = False
        self.__rate = rospy.Rate(1)
        self.__status = ''
        self.__stop_requested = False
        self.__thread = None

        # Publisher
        self.__status_publisher = rospy.Publisher('/ib2_user/status', UserNodeStatus, queue_size=1)
        self.__complete_publisher = rospy.Publisher('/ib2_user/complete', Time, queue_size=1)
        self.__goal_publisher = rospy.Publisher('/ctl/command/goal', CtlCommandActionGoal, queue_size=10)

        # Subscriber
        self.__subscriber_start = rospy.Subscriber('/ib2_user/start', UserLogic, self.__callback_start)

        # Service server
        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing)

        # カメラ購読用カウンタ
        self.__main_image_raw_count = 0
        self.__left_image_raw_count = 0
        self.__right_image_raw_count = 0

        # 障害物回避・移動用の状態変数
        self.__prev_center_patch = None
        self.__danger = 0.0
        self.__yaw_offset_deg = 0.0
        self.__reach_scale = 1.0
        self.__state_lock = threading.Lock()

    def __enable_ctl_system(self):
        services_to_try = ['/ctl/ctl_on', '/ctl/nav_on', '/ctl/on']
        for srv_name in services_to_try:
            try:
                rospy.wait_for_service(srv_name, timeout=1.0)
                ctl_on_srv = rospy.ServiceProxy(srv_name, Trigger)
                resp = ctl_on_srv()
                rospy.loginfo(f"Successfully called {srv_name}: {resp.message}")
                return True
            except (rospy.ROSException, rospy.ServiceException):
                continue

        rospy.logwarn("Could not call CTL ON service directly. Ensure GSE is in CTL/NAV mode.")
        return False

    def __send_goal(self, target_x, target_y, target_z, roll_deg, pitch_deg, yaw_deg):
        if rospy.is_shutdown() or self.__stop_requested:
            return

        q = quaternion_from_euler(
            math.radians(roll_deg),
            math.radians(pitch_deg),
            math.radians(yaw_deg)
        )

        msg = CtlCommandActionGoal()
        now = rospy.Time.now()

        msg.header.stamp = now
        msg.header.frame_id = "iss_body"
        msg.goal_id.stamp = now
        msg.goal_id.id = f"wp_{now.to_nsec()}"

        def set_target_fields(target_obj):
            target_obj.header.stamp = now
            target_obj.header.frame_id = "iss_body"
            target_obj.pose.position.x = float(target_x)
            target_obj.pose.position.y = float(target_y)
            target_obj.pose.position.z = float(target_z)
            target_obj.pose.orientation.x = q[0]
            target_obj.pose.orientation.y = q[1]
            target_obj.pose.orientation.z = q[2]
            target_obj.pose.orientation.w = q[3]

        if hasattr(msg.goal, 'goal'):
            if hasattr(msg.goal.goal, 'target'):
                set_target_fields(msg.goal.goal.target)
            if hasattr(msg.goal.goal, 'type'):
                msg.goal.goal.type.type = self.MODE_MOVE_ABS

        for attr in ['cmd', 'ctl_cmd']:
            if hasattr(msg.goal, attr):
                cmd_obj = getattr(msg.goal, attr)
                if hasattr(cmd_obj, 'target'):
                    set_target_fields(cmd_obj.target)
                if hasattr(cmd_obj, 'type'):
                    cmd_obj.type.type = self.MODE_MOVE_ABS

        if hasattr(msg.goal, 'target'):
            set_target_fields(msg.goal.target)
        if hasattr(msg.goal, 'type'):
            msg.goal.type.type = self.MODE_MOVE_ABS

        rospy.loginfo(
            f"Sending Goal: x={target_x:.2f}, y={target_y:.2f}, z={target_z:.2f}, yaw={yaw_deg:.1f}deg"
        )

        for _ in range(3):
            if self.__stop_requested or rospy.is_shutdown():
                return
            self.__goal_publisher.publish(msg)
            rospy.sleep(0.1)

    def __compute_danger_from_image(self, msg: Image) -> float:
        """
        カメラ画像の中央領域のフレーム間変化量から接近・変化度 [0.0, 1.0] を算出
        """
        if msg.height == 0 or msg.step == 0 or len(msg.data) == 0:
            return 0.0

        arr = np.frombuffer(msg.data, dtype=np.uint8)
        expected_size = msg.height * msg.step
        if arr.size < expected_size:
            return 0.0

        rows = arr[:expected_size].reshape((msg.height, msg.step))
        channels = max(1, msg.step // max(1, msg.width))
        usable_cols = msg.width * channels
        if usable_cols > msg.step:
            return 0.0

        img = rows[:, :usable_cols].reshape((msg.height, msg.width, channels)).astype(np.float32)
        gray = img.mean(axis=2)

        h0, h1 = int(msg.height * 0.25), int(msg.height * 0.75)
        w0, w1 = int(msg.width * 0.25), int(msg.width * 0.75)
        center = gray[h0:h1, w0:w1]

        if center.size == 0:
            return 0.0

        if self.__prev_center_patch is None or self.__prev_center_patch.shape != center.shape:
            self.__prev_center_patch = center
            return 0.0

        diff = np.abs(center - self.__prev_center_patch)
        mean_diff = float(np.mean(diff))
        self.__prev_center_patch = center

        danger = (mean_diff - 2.0) / 23.0
        return float(np.clip(danger, 0.0, 1.0))

    def __callback_for_avoidance_image(self, msg: Image):
        danger = self.__compute_danger_from_image(msg)
        yaw_offset_deg, reach_scale = fuzzy_obstacle_avoidance(danger)

        with self.__state_lock:
            self.__danger = danger
            self.__yaw_offset_deg = yaw_offset_deg
            self.__reach_scale = reach_scale
            self.__main_image_raw_count += 1
            self.__status = (
                f"avoid d:{self.__danger:.2f} "
                f"yaw_off:{self.__yaw_offset_deg:.1f} "
                f"scale:{self.__reach_scale:.2f} "
                f"cnt:{self.__main_image_raw_count}"
            )

    def __process_fuzzy_obstacle_avoidance(self):
        """
        カメラ映像のファジィ推論結果に応じて、目標座標とヨー角を調整しながら移動する処理
        """
        with self.__state_lock:
            self.__prev_center_patch = None
            self.__danger = 0.0
            self.__yaw_offset_deg = 0.0
            self.__reach_scale = 1.0

        rospy.sleep(1.5)
        self.__enable_ctl_system()
        rospy.sleep(1.0)

        sub = rospy.Subscriber('/camera_main/image_raw', Image, self.__callback_for_avoidance_image)

        # ベース目標位置（必要に応じて調整）
        base_target_x = 1.5
        base_target_y = 0.0
        base_target_z = 0.0
        base_yaw_deg = 0.0

        last_sent_x = None
        last_sent_yaw = None
        last_send_time = rospy.Time(0)

        execution_time = rospy.Duration(secs=30)
        start_time = rospy.Time.now()
        loop_rate = rospy.Rate(5)

        while not rospy.is_shutdown() and not self.__stop_requested and (rospy.Time.now() - start_time < execution_time):
            with self.__state_lock:
                danger = self.__danger
                yaw_offset = self.__yaw_offset_deg
                reach_scale = self.__reach_scale

            # 危険度が高いほど前進Xを抑え、ヨー角を振って回避姿勢をとる
            cmd_x = base_target_x * reach_scale
            cmd_yaw = base_yaw_deg + (yaw_offset if danger >= 0.25 else 0.0)

            now = rospy.Time.now()
            goal_changed = (
                last_sent_x is None
                or abs(cmd_x - last_sent_x) >= 0.15
                or abs(cmd_yaw - last_sent_yaw) >= 5.0
            )
            time_elapsed = (now - last_send_time).to_sec() >= 2.0

            if goal_changed and time_elapsed:
                self.__send_goal(
                    target_x=cmd_x,
                    target_y=base_target_y,
                    target_z=base_target_z,
                    roll_deg=0.0,
                    pitch_deg=0.0,
                    yaw_deg=cmd_yaw,
                )
                last_sent_x = cmd_x
                last_sent_yaw = cmd_yaw
                last_send_time = now

            loop_rate.sleep()

        sub.unregister()

        # 終了時に元の姿勢・近傍へ戻す場合（停止要求時はスキップ）
        if not self.__stop_requested and not rospy.is_shutdown():
            self.__send_goal(
                target_x=0.05,
                target_y=0.0,
                target_z=0.0,
                roll_deg=0.0,
                pitch_deg=0.0,
                yaw_deg=0.0,
            )

    def __process_subscribe_camera_images(self):
        camera_main_subscriber = rospy.Subscriber('/camera_main/image_raw', Image, self.__callback_for_image_raw)

        def camera_left_callback(msg):
            self.__status = 'left stamp:{} data[0]:{} count-main:{} count-left:{} count-right:{}'.format(
                msg.header.stamp,
                msg.data[0],
                self.__main_image_raw_count,
                self.__left_image_raw_count,
                self.__right_image_raw_count)
            self.__left_image_raw_count = self.__left_image_raw_count + 1
        camera_left_subscriber = rospy.Subscriber('/camera_left/image_raw', Image, camera_left_callback)

        execution_time = rospy.Duration(secs=60)
        start_time = rospy.Time.now()
        while not self.__stop_requested and (rospy.Time.now() - start_time < execution_time):
            try:
                msg = rospy.wait_for_message('/camera_right', Image, timeout=1)
                stamp = msg.header.stamp
                sample_data_str = str(msg.data[0])
            except rospy.exceptions.ROSException:
                stamp = rospy.Time.now()
                sample_data_str = '-'

            self.__status = 'right stamp:{} data[0]:{} count-main:{} count-left:{} count-right:{}'.format(
                stamp,
                sample_data_str,
                self.__main_image_raw_count,
                self.__left_image_raw_count,
                self.__right_image_raw_count)
            self.__right_image_raw_count = self.__right_image_raw_count + 1
        camera_main_subscriber.unregister()
        camera_left_subscriber.unregister()

    def __callback_for_image_raw(self, msg):
        self.__status = 'main stamp:{} data[0]:{} count-main:{} count-left:{} count-right:{}'.format(
            msg.header.stamp,
            msg.data[0],
            self.__main_image_raw_count,
            self.__left_image_raw_count,
            self.__right_image_raw_count)
        self.__main_image_raw_count = self.__main_image_raw_count + 1

    def __process_complete(self):
        self.__status = 'process_complete'
        rospy.loginfo('Finish processing and notifying platform...')

        complete_msg = Time()
        complete_msg.data = rospy.Time.now()

        for _ in range(5):
            self.__complete_publisher.publish(complete_msg)
            rospy.sleep(0.1)

        self.__logic_in_progress = False
        self.__status = ''
        self.__current_logic = None
        rospy.loginfo('Notification sent successfully.')

    def __process_execution(self, process_list):
        for process in process_list:
            if self.__stop_requested:
                break
            rospy.loginfo('Call {}'.format(process.__name__))
            process()

    def __callback_start(self, msg):
        rospy.loginfo('start {}'.format(msg))

        if self.__logic_in_progress:
            self.__status = 'Another logic is running: {}'.format(self.__current_logic)
            rospy.loginfo(self.__status)
            return

        if msg.id == 1:
            process_list = [
                self.__process_subscribe_camera_images,
                self.__process_complete,
            ]
            self.__thread = threading.Thread(target=self.__process_execution, args=[process_list])
            self.__thread.start()

        elif msg.id == 2:
            process_list = [
                self.__process_fuzzy_obstacle_avoidance,
                self.__process_complete,
            ]
            self.__thread = threading.Thread(target=self.__process_execution, args=[process_list])
            self.__thread.start()

        else:
            self.__status = 'Unimplemented logic: {}'.format(msg)
            rospy.logwarn(self.__status)
            return

        self.__logic_in_progress = True
        self.__current_logic = msg

    def __stop_processing(self, request):
        self.__stop_requested = True
        if self.__thread:
            self.__thread.join()
            self.__thread = None

        self.__logic_in_progress = False
        self.__status = ''
        self.__current_logic = None
        rospy.loginfo('finish processing')

        self.__stop_requested = False
        return StopProcessingUserNodeResponse(result=StopProcessingUserNodeResponse.SUCCESS)

    def run(self):
        rospy.loginfo('TEST before loop')
        while not rospy.is_shutdown():
            rospy.loginfo('TEST loop')
            msg = list(self.__status.encode(encoding='utf-8')[:UserTemplate.MAX_MSG_SIZE])
            if len(msg) < UserTemplate.MAX_MSG_SIZE:
                msg.extend([0]*(UserTemplate.MAX_MSG_SIZE-len(msg)))
            self.__status_publisher.publish(UserNodeStatus(
                stamp=rospy.Time.now(),
                msg=msg
            ))
            self.__rate.sleep()


if __name__ == '__main__':
    rospy.loginfo('TEST main')
    UserTemplate().run()
