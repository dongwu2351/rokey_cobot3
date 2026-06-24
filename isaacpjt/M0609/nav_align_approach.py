#!/usr/bin/env python3
import json
import time

from std_msgs.msg import String
from geometry_msgs.msg import PointStamped
import math

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


# ============================================================
# Nav2 목표 위치: map 좌표계 기준
# ============================================================

GOAL_X = 3.779
GOAL_Y = 4.773
GOAL_YAW_DEG = 90.0


# ============================================================
# Nav2 도착 후 정밀 방향 정렬
# ============================================================

ALIGN_YAW_DEG = 90.0

MAX_ANGULAR_SPEED = 0.70
MEDIUM_ANGULAR_SPEED = 0.35
MIN_ANGULAR_SPEED = 0.15

YAW_TOLERANCE_DEG = 1.0


# ============================================================
# 정렬 후 전진 미세 접근
# ============================================================

ODOM_TOPIC = "/chassis/odom"

FINE_DISTANCE = 0.30
FINE_LINEAR_SPEED = 0.10
STALL_TIMEOUT_SEC = 2.0
STALL_PROGRESS_EPSILON = 0.002
STALL_MIN_DISTANCE = 0.03


# 제어 주기
CONTROL_PERIOD = 0.05

# ============================================================
# M0609 Pick & Place 연동
# ============================================================

PICK_COMMAND_TOPIC = "/m0609/pick_load_command"
PICK_STATUS_TOPIC = "/m0609/pick_load_status"
OBJECT_POSE_TOPIC = "/detected_object_pose"

# 물체 좌표와 적재 좌표의 기준
# 현재는 M0609 base_link 기준 좌표를 사용한다고 가정
PICK_COORD_FRAME = "world"

# 물체를 내려놓을 위치
DROP_POSITION = [
    3.632485,
    6.064734,
    0.340,
]

# 그리퍼 목표 폭 5cm
GRIPPER_WIDTH_M = 0.05

def normalize_angle(angle: float) -> float:
    """각도를 -pi ~ pi 범위로 정규화한다."""
    return math.atan2(
        math.sin(angle),
        math.cos(angle),
    )


class NavAlignApproach(Node):
    def __init__(self):
        super().__init__("nav_align_approach")

        # Nav2 action
        self.nav_client = ActionClient(
            self,
            NavigateToPose,
            "/navigate_to_pose",
        )

        # Carter 속도 명령
        self.cmd_vel_pub = self.create_publisher(
            Twist,
            "/cmd_vel",
            10,
        )

        # 최종 접근 거리 측정용 odometry
        self.odom_sub = self.create_subscription(
            Odometry,
            ODOM_TOPIC,
            self.odom_callback,
            10,
        )

        # ====================================================
        # M0609 Pick & Place 연동
        # ====================================================

        # 브리지로 Pick 명령을 보내는 Publisher
        self.pick_command_pub = self.create_publisher(
            String,
            PICK_COMMAND_TOPIC,
            10,
        )

        # Isaac Sim에서 전달되는 작업 상태 Subscriber
        self.pick_status_sub = self.create_subscription(
            String,
            PICK_STATUS_TOPIC,
            self.pick_status_callback,
            10,
        )

        # 물체 검출 노드에서 좌표를 받는 Subscriber
        self.object_pose_sub = self.create_subscription(
            PointStamped,
            OBJECT_POSE_TOPIC,
            self.object_pose_callback,
            10,
        )

        # 검출된 물체의 M0609 로컬 좌표
        self.detected_object_position = [
            4.907639,
            6.904580,
            0.252067,
        ]

        # 현재 수행 중인 Pick 명령 ID
        self.pick_command_id = None

        # 동일 명령 중복 전송 방지
        self.pick_command_sent = False

        # map → base_link 현재 방향 확인용 TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self,
        )

        self.state = "IDLE"

        self.goal_handle = None
        self.control_timer = None
        self.delay_timer = None

        self.target_align_yaw = math.radians(
            ALIGN_YAW_DEG
        )

        self.latest_odom_x = None
        self.latest_odom_y = None

        self.approach_start_x = None
        self.approach_start_y = None
        self.last_progress_distance = 0.0
        self.last_progress_time_ns = 0

        self.get_logger().info(
            f"Nav2 이동 → 1차 정렬 → "
            f"{FINE_DISTANCE * 100:.0f}cm 접근 → 최종 정렬"
        )

    # ========================================================
    # Nav2 목표 전송
    # ========================================================

    def start(self):
        self.get_logger().info(
            "/navigate_to_pose 서버를 기다리는 중..."
        )

        if not self.nav_client.wait_for_server(
            timeout_sec=10.0
        ):
            self.get_logger().error(
                "Nav2 action server를 찾지 못했습니다."
            )
            self.finish()
            return

        goal_msg = NavigateToPose.Goal()

        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = (
            self.get_clock().now().to_msg()
        )

        goal_msg.pose.pose.position.x = GOAL_X
        goal_msg.pose.pose.position.y = GOAL_Y
        goal_msg.pose.pose.position.z = 0.0

        yaw_rad = math.radians(GOAL_YAW_DEG)

        goal_msg.pose.pose.orientation.x = 0.0
        goal_msg.pose.pose.orientation.y = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(
            yaw_rad / 2.0
        )
        goal_msg.pose.pose.orientation.w = math.cos(
            yaw_rad / 2.0
        )

        self.get_logger().info(
            "\n"
            "========== Nav2 목표 ==========\n"
            f"x       = {GOAL_X:.3f}\n"
            f"y       = {GOAL_Y:.3f}\n"
            f"yaw deg = {GOAL_YAW_DEG:.3f}°\n"
            "==============================="
        )

        self.state = "NAVIGATING"

        future = self.nav_client.send_goal_async(
            goal_msg,
            feedback_callback=self.nav_feedback_callback,
        )

        future.add_done_callback(
            self.nav_goal_response_callback
        )

    def nav_goal_response_callback(self, future):
        try:
            self.goal_handle = future.result()

        except Exception as error:
            self.get_logger().error(
                f"Nav2 목표 전송 실패: {error}"
            )
            self.finish()
            return

        if not self.goal_handle.accepted:
            self.get_logger().error(
                "Nav2가 목표를 거부했습니다."
            )
            self.finish()
            return

        self.get_logger().info(
            "Nav2 목표가 승인되었습니다."
        )

        result_future = (
            self.goal_handle.get_result_async()
        )

        result_future.add_done_callback(
            self.nav_result_callback
        )

    def nav_feedback_callback(self, feedback_msg):
        if self.state != "NAVIGATING":
            return

        distance = (
            feedback_msg.feedback.distance_remaining
        )

        self.get_logger().info(
            f"Nav2 남은 거리: {distance:.3f} m",
            throttle_duration_sec=1.0,
        )

    def nav_result_callback(self, future):
        try:
            wrapped_result = future.result()

        except Exception as error:
            self.get_logger().error(
                f"Nav2 결과 수신 실패: {error}"
            )
            self.finish()
            return

        if (
            wrapped_result.status
            != GoalStatus.STATUS_SUCCEEDED
        ):
            self.get_logger().error(
                f"Nav2 주행 실패. 상태 코드: "
                f"{wrapped_result.status}"
            )
            self.finish()
            return

        self.get_logger().info(
            "Nav2 작업 위치 도착 완료."
        )

        self.stop_robot()

        # Nav2의 마지막 cmd_vel이 완전히 끝날 시간을 준다.
        self.state = "WAITING_BEFORE_ALIGN"

        self.delay_timer = self.create_timer(
            1.0,
            self.start_alignment_once,
        )

    # ========================================================
    # 1차 yaw 정렬 시작
    # ========================================================

    def start_alignment_once(self):
        if self.state != "WAITING_BEFORE_ALIGN":
            return

        if self.delay_timer is not None:
            self.delay_timer.cancel()
            self.delay_timer = None

        self.state = "ALIGNING_FIRST"

        self.get_logger().info(
            f"1차 방향을 {ALIGN_YAW_DEG:.3f}°로 정렬합니다."
        )

        if self.control_timer is not None:
            self.control_timer.cancel()
            self.control_timer = None

        self.control_timer = self.create_timer(
            CONTROL_PERIOD,
            self.control_loop,
        )

    # ========================================================
    # 현재 yaw 확인
    # ========================================================

    def get_current_yaw(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                "map",
                "base_link",
                Time(),
                timeout=Duration(seconds=0.5),
            )

        except TransformException as error:
            self.get_logger().warning(
                f"map → base_link TF 대기 중: {error}",
                throttle_duration_sec=1.0,
            )
            return None

        q = transform.transform.rotation

        sin_yaw = 2.0 * (
            q.w * q.z
            + q.x * q.y
        )

        cos_yaw = 1.0 - 2.0 * (
            q.y * q.y
            + q.z * q.z
        )

        return math.atan2(
            sin_yaw,
            cos_yaw,
        )

    # ========================================================
    # 방향 정렬
    # ========================================================

    def align_robot(self, final_alignment: bool):
        current_yaw = self.get_current_yaw()

        if current_yaw is None:
            return

        error = normalize_angle(
            self.target_align_yaw - current_yaw
        )

        current_deg = math.degrees(current_yaw)
        error_deg = math.degrees(error)
        abs_error_deg = abs(error_deg)

        phase = (
            "최종 정렬"
            if final_alignment
            else "1차 정렬"
        )

        self.get_logger().info(
            f"{phase}: 현재={current_deg:.2f}°, "
            f"목표={ALIGN_YAW_DEG:.2f}°, "
            f"오차={error_deg:.2f}°",
            throttle_duration_sec=0.25,
        )

        # 오차가 허용 범위 안에 들어왔을 때만 정렬 완료
        if abs_error_deg <= YAW_TOLERANCE_DEG:
            self.stop_robot()

            if self.control_timer is not None:
                self.control_timer.cancel()
                self.control_timer = None

            # 최종 정렬 완료
            if final_alignment:
                self.get_logger().info(
                    f"최종 방향 정렬 완료: "
                    f"{current_deg:.2f}°"
                )

                # 물체 검출 결과를 기다리는 상태로 전환
                self.state = "WAITING_OBJECT"

                self.get_logger().info(
                    "AMR 주행 완료. "
                    "물체 검출 좌표를 기다립니다."
                )

                # 주행 전에 이미 물체 좌표를 받은 경우
                if self.detected_object_position is not None:
                    self.send_pick_command()

            # 1차 정렬 완료
            else:
                self.get_logger().info(
                    f"1차 방향 정렬 완료: "
                    f"{current_deg:.2f}°"
                )

                self.state = "WAITING_BEFORE_APPROACH"

                self.delay_timer = self.create_timer(
                    0.5,
                    self.start_approach_once,
                )

            return

        # 아직 목표 각도에 도달하지 않은 경우 회전
        if abs_error_deg > 15.0:
            angular_speed = MAX_ANGULAR_SPEED

        elif abs_error_deg > 5.0:
            angular_speed = MEDIUM_ANGULAR_SPEED

        else:
            angular_speed = MIN_ANGULAR_SPEED

        # 오차 부호에 따라 좌회전 또는 우회전
        angular_speed = math.copysign(
            angular_speed,
            error,
        )

        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.angular.z = angular_speed

        self.cmd_vel_pub.publish(cmd)

    # ========================================================
    # Odometry 수신
    # ========================================================

    def odom_callback(self, msg: Odometry):
        self.latest_odom_x = msg.pose.pose.position.x
        self.latest_odom_y = msg.pose.pose.position.y

    def object_pose_callback(self, msg: PointStamped):
        self.detected_object_position = [
            float(msg.point.x),
            float(msg.point.y),
            float(msg.point.z),
        ]

        self.get_logger().info(
            "물체 좌표 수신: "
            f"frame={msg.header.frame_id}, "
            f"x={msg.point.x:.3f}, "
            f"y={msg.point.y:.3f}, "
            f"z={msg.point.z:.3f}",
            throttle_duration_sec=1.0,
        )

        # AMR 주행과 최종 정렬이 이미 끝났다면
        # 물체 좌표를 받는 즉시 Pick 명령 전송
        if (
            self.state == "WAITING_OBJECT"
            and not self.pick_command_sent
        ):
            self.send_pick_command()

    def send_pick_command(self):
        if self.pick_command_sent:
            return

        if self.detected_object_position is None:
            self.get_logger().warning(
                "검출된 물체 좌표가 없어 Pick 명령을 "
                "보낼 수 없습니다."
            )
            return

        subscriber_count = (
            self.pick_command_pub.get_subscription_count()
        )

        if subscriber_count == 0:
            self.get_logger().warning(
                f"{PICK_COMMAND_TOPIC} Subscriber가 없습니다. "
                "m0609_pick_load_ros_file_bridge.py를 "
                "먼저 실행해야 합니다."
            )
            return

        self.pick_command_id = str(
            int(time.time() * 1000)
        )

        payload = {
            "id": self.pick_command_id,
            "mode": "coord_only",
            "frame": PICK_COORD_FRAME,
            "start": self.detected_object_position,
            "end": DROP_POSITION,
            "gripper_width_m": GRIPPER_WIDTH_M,
        }

        msg = String()
        msg.data = json.dumps(
            payload,
            ensure_ascii=False,
        )

        self.pick_command_pub.publish(msg)

        self.pick_command_sent = True
        self.state = "WAITING_PICK_RESULT"

        self.get_logger().info(
            "\n"
            "========== M0609 Pick 명령 ==========\n"
            f"id    = {self.pick_command_id}\n"
            f"frame = {PICK_COORD_FRAME}\n"
            f"start = {self.detected_object_position}\n"
            f"end   = {DROP_POSITION}\n"
            "======================================"
        )

    def pick_status_callback(self, msg: String):
        try:
            status = json.loads(msg.data)

        except json.JSONDecodeError as error:
            self.get_logger().warning(
                f"Pick 상태 JSON 해석 실패: {error}"
            )
            return

        status_state = str(
            status.get("state", "")
        )

        status_id = status.get("id")

        # 다른 명령의 상태라면 무시
        if (
            self.pick_command_id is not None
            and status_id is not None
            and str(status_id) != self.pick_command_id
        ):
            return

        if status_state == "running":
            self.get_logger().info(
                "M0609 Pick & Place 작업 중...",
                throttle_duration_sec=1.0,
            )

        elif status_state == "done":
            self.get_logger().info(
                "M0609 Pick & Place 작업 완료"
            )

            self.state = "DONE"
            self.finish()

        elif status_state in (
            "error",
            "command_error",
            "failed",
        ):
            self.get_logger().error(
                f"M0609 Pick & Place 실패: {status}"
            )

            self.state = "DONE"
            self.finish()

    # ========================================================
    # 미세 접근 시작
    # ========================================================

    def start_approach_once(self):
        if self.state != "WAITING_BEFORE_APPROACH":
            return

        if self.delay_timer is not None:
            self.delay_timer.cancel()
            self.delay_timer = None

        if (
            self.latest_odom_x is None
            or self.latest_odom_y is None
        ):
            self.get_logger().warning(
                f"{ODOM_TOPIC} 데이터 대기 중..."
            )

            self.delay_timer = self.create_timer(
                0.5,
                self.start_approach_once,
            )
            return

        self.approach_start_x = self.latest_odom_x
        self.approach_start_y = self.latest_odom_y
        self.last_progress_distance = 0.0
        self.last_progress_time_ns = (
            self.get_clock().now().nanoseconds
        )

        self.state = "APPROACHING"

        self.get_logger().info(
            f"앞으로 {FINE_DISTANCE:.2f} m "
            f"미세 접근을 시작합니다."
        )

        if self.control_timer is not None:
            self.control_timer.cancel()
            self.control_timer = None

        self.control_timer = self.create_timer(
            CONTROL_PERIOD,
            self.control_loop,
        )

    # ========================================================
    # 미세 접근
    # ========================================================

    def approach_robot(self):
        if (
            self.latest_odom_x is None
            or self.latest_odom_y is None
            or self.approach_start_x is None
            or self.approach_start_y is None
        ):
            return

        moved_distance = math.hypot(
            self.latest_odom_x - self.approach_start_x,
            self.latest_odom_y - self.approach_start_y,
        )

        now_ns = self.get_clock().now().nanoseconds

        self.get_logger().info(
            f"미세 접근 거리: "
            f"{moved_distance:.3f} / "
            f"{FINE_DISTANCE:.3f} m",
            throttle_duration_sec=0.5,
        )

        # 정상적으로 목표 거리까지 이동한 경우
        if moved_distance >= FINE_DISTANCE:
            self.complete_approach(
                moved_distance,
                "목표 거리 도달",
            )
            return

        # 일정 거리 이상 진행하면 마지막 진행 시간 갱신
        if (
            moved_distance - self.last_progress_distance
            >= STALL_PROGRESS_EPSILON
        ):
            self.last_progress_distance = moved_distance
            self.last_progress_time_ns = now_ns

        stalled_seconds = (
            now_ns - self.last_progress_time_ns
        ) / 1_000_000_000

        # 물리적으로 막혀 더 이상 이동하지 못하는 경우
        if (
            moved_distance >= STALL_MIN_DISTANCE
            and stalled_seconds >= STALL_TIMEOUT_SEC
        ):
            self.get_logger().warning(
                f"{STALL_TIMEOUT_SEC:.1f}초 동안 "
                f"이동 변화가 없어 물리적 정지로 판단합니다. "
                f"현재 이동 거리: {moved_distance:.3f} m"
            )

            self.complete_approach(
                moved_distance,
                "물리적 이동 한계",
            )
            return

        cmd = Twist()
        cmd.linear.x = FINE_LINEAR_SPEED
        cmd.angular.z = 0.0

        self.cmd_vel_pub.publish(cmd)
        

    # ========================================================
    # 최종 방향 정렬 시작
    # ========================================================
    def complete_approach(
        self,
        moved_distance: float,
        reason: str,
    ):
        self.stop_robot()

        if self.control_timer is not None:
            self.control_timer.cancel()
            self.control_timer = None

        self.get_logger().info(
            f"미세 접근 종료: {moved_distance:.3f} m "
            f"({reason})"
        )

        self.state = "WAITING_BEFORE_FINAL_ALIGN"

        self.delay_timer = self.create_timer(
            0.5,
            self.start_final_alignment_once,
        )

    def start_final_alignment_once(self):
        if self.state != "WAITING_BEFORE_FINAL_ALIGN":
            return

        if self.delay_timer is not None:
            self.delay_timer.cancel()
            self.delay_timer = None

        self.state = "ALIGNING_FINAL"

        self.get_logger().info(
            f"최종 방향을 "
            f"{ALIGN_YAW_DEG:.3f}°로 정렬합니다."
        )

        if self.control_timer is not None:
            self.control_timer.cancel()
            self.control_timer = None

        self.control_timer = self.create_timer(
            CONTROL_PERIOD,
            self.control_loop,
        )

    # ========================================================
    # 공통 제어 루프
    # ========================================================

    def control_loop(self):
        if self.state == "ALIGNING_FIRST":
            self.align_robot(
                final_alignment=False
            )

        elif self.state == "APPROACHING":
            self.approach_robot()

        elif self.state == "ALIGNING_FINAL":
            self.align_robot(
                final_alignment=True
            )

    # ========================================================
    # 정지 및 종료
    # ========================================================

    def stop_robot(self):
        stop = Twist()

        for _ in range(20):
            self.cmd_vel_pub.publish(stop)

    def finish(self):
        self.stop_robot()

        if self.control_timer is not None:
            self.control_timer.cancel()
            self.control_timer = None

        if self.delay_timer is not None:
            self.delay_timer.cancel()
            self.delay_timer = None

        if rclpy.ok():
            rclpy.shutdown()


def main():
    rclpy.init()

    node = NavAlignApproach()

    try:
        node.start()
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().warning(
            "사용자가 작업을 중단했습니다."
        )

        if rclpy.ok():
            node.stop_robot()

    finally:
        if rclpy.ok():
            node.stop_robot()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()