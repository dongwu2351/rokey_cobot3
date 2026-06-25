#!/usr/bin/env python3
"""AMR navigation node extracted from M0609/nav_align_approach.py."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


DEFAULT_GOAL_X = 3.779
DEFAULT_GOAL_Y = 4.773
DEFAULT_GOAL_YAW_DEG = 90.0
DEFAULT_ALIGN_YAW_DEG = 90.0
DEFAULT_FINE_DISTANCE = 0.80

ODOM_TOPIC = "/chassis/odom"
CMD_VEL_TOPIC = "/cmd_vel"
NAV_ACTION_NAME = "/navigate_to_pose"

MAX_ANGULAR_SPEED = 0.70
MEDIUM_ANGULAR_SPEED = 0.35
MIN_ANGULAR_SPEED = 0.15
YAW_TOLERANCE_DEG = 1.0

FINE_LINEAR_SPEED = 0.10
STALL_TIMEOUT_SEC = 2.0
STALL_PROGRESS_EPSILON = 0.002
STALL_MIN_DISTANCE = 0.03

CONTROL_PERIOD = 0.05


@dataclass
class AmrGoal:
    """Map-frame destination and post-Nav2 alignment settings."""

    goal_x: float = DEFAULT_GOAL_X
    goal_y: float = DEFAULT_GOAL_Y
    goal_yaw_deg: float = DEFAULT_GOAL_YAW_DEG
    align_yaw_deg: float = DEFAULT_ALIGN_YAW_DEG
    fine_distance: float = DEFAULT_FINE_DISTANCE


@dataclass
class AmrNavigationResult:
    """Final AMR result passed to the orchestrator."""

    success: bool
    state: str
    message: str
    moved_distance: float | None = None


AmrDoneCallback = Callable[[AmrNavigationResult], None]


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class AmrNavigator(Node):
    """Nav2 goal sender with yaw alignment and odom-based fine approach."""

    def __init__(self, node_name: str = "amr_navigator") -> None:
        super().__init__(node_name)

        self.nav_client = ActionClient(self, NavigateToPose, NAV_ACTION_NAME)
        self.cmd_vel_pub = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)
        self.odom_sub = self.create_subscription(
            Odometry,
            ODOM_TOPIC,
            self.odom_callback,
            10,
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.goal = AmrGoal()
        self.done_callback: AmrDoneCallback | None = None
        self.result_reported = False

        self.state = "IDLE"
        self.goal_handle = None
        self.control_timer = None
        self.delay_timer = None

        self.target_align_yaw = math.radians(self.goal.align_yaw_deg)
        self.latest_odom_x: float | None = None
        self.latest_odom_y: float | None = None
        self.approach_start_x: float | None = None
        self.approach_start_y: float | None = None
        self.last_progress_distance = 0.0
        self.last_progress_time_ns = 0

    def start(
        self,
        goal: AmrGoal | None = None,
        on_done: AmrDoneCallback | None = None,
    ) -> None:
        """Start Nav2 movement, then align, approach, and align again."""
        self.goal = goal or AmrGoal()
        self.done_callback = on_done
        self.result_reported = False
        self.target_align_yaw = math.radians(self.goal.align_yaw_deg)

        self.get_logger().info(
            "Nav2 move -> first align -> "
            f"{self.goal.fine_distance * 100:.0f}cm approach -> final align"
        )
        self.get_logger().info(f"waiting for {NAV_ACTION_NAME} server...")

        if not self.nav_client.wait_for_server(timeout_sec=10.0):
            self._complete(False, "Nav2 action server was not found.")
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(self.goal.goal_x)
        goal_msg.pose.pose.position.y = float(self.goal.goal_y)
        goal_msg.pose.pose.position.z = 0.0

        yaw_rad = math.radians(self.goal.goal_yaw_deg)
        goal_msg.pose.pose.orientation.x = 0.0
        goal_msg.pose.pose.orientation.y = 0.0
        goal_msg.pose.pose.orientation.z = math.sin(yaw_rad / 2.0)
        goal_msg.pose.pose.orientation.w = math.cos(yaw_rad / 2.0)

        self.get_logger().info(
            "\n"
            "========== Nav2 goal ==========\n"
            f"x       = {self.goal.goal_x:.3f}\n"
            f"y       = {self.goal.goal_y:.3f}\n"
            f"yaw deg = {self.goal.goal_yaw_deg:.3f}\n"
            "==============================="
        )

        self.state = "NAVIGATING"
        future = self.nav_client.send_goal_async(
            goal_msg,
            feedback_callback=self.nav_feedback_callback,
        )
        future.add_done_callback(self.nav_goal_response_callback)

    def nav_goal_response_callback(self, future) -> None:
        try:
            self.goal_handle = future.result()
        except Exception as error:
            self._complete(False, f"failed to send Nav2 goal: {error}")
            return

        if not self.goal_handle.accepted:
            self._complete(False, "Nav2 rejected the goal.")
            return

        self.get_logger().info("Nav2 goal accepted.")
        result_future = self.goal_handle.get_result_async()
        result_future.add_done_callback(self.nav_result_callback)

    def nav_feedback_callback(self, feedback_msg) -> None:
        if self.state != "NAVIGATING":
            return

        distance = feedback_msg.feedback.distance_remaining
        self.get_logger().info(
            f"Nav2 remaining distance: {distance:.3f} m",
            throttle_duration_sec=1.0,
        )

    def nav_result_callback(self, future) -> None:
        try:
            wrapped_result = future.result()
        except Exception as error:
            self._complete(False, f"failed to receive Nav2 result: {error}")
            return

        if wrapped_result.status != GoalStatus.STATUS_SUCCEEDED:
            self._complete(False, f"Nav2 failed with status: {wrapped_result.status}")
            return

        self.get_logger().info("Nav2 destination reached.")
        self.stop_robot()

        self.state = "WAITING_BEFORE_ALIGN"
        self.delay_timer = self.create_timer(1.0, self.start_alignment_once)

    def start_alignment_once(self) -> None:
        if self.state != "WAITING_BEFORE_ALIGN":
            return

        self._cancel_delay_timer()
        self.state = "ALIGNING_FIRST"
        self.get_logger().info(
            f"first yaw alignment target: {self.goal.align_yaw_deg:.3f} deg"
        )
        self._restart_control_timer()

    def get_current_yaw(self) -> float | None:
        try:
            transform = self.tf_buffer.lookup_transform(
                "map",
                "base_link",
                Time(),
                timeout=Duration(seconds=0.5),
            )
        except TransformException as error:
            self.get_logger().warning(
                f"waiting for map -> base_link TF: {error}",
                throttle_duration_sec=1.0,
            )
            return None

        q = transform.transform.rotation
        sin_yaw = 2.0 * (q.w * q.z + q.x * q.y)
        cos_yaw = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(sin_yaw, cos_yaw)

    def align_robot(self, final_alignment: bool) -> None:
        current_yaw = self.get_current_yaw()
        if current_yaw is None:
            return

        error = normalize_angle(self.target_align_yaw - current_yaw)
        current_deg = math.degrees(current_yaw)
        error_deg = math.degrees(error)
        abs_error_deg = abs(error_deg)
        phase = "final align" if final_alignment else "first align"

        self.get_logger().info(
            f"{phase}: current={current_deg:.2f}, "
            f"target={self.goal.align_yaw_deg:.2f}, error={error_deg:.2f} deg",
            throttle_duration_sec=0.25,
        )

        if abs_error_deg <= YAW_TOLERANCE_DEG:
            self.stop_robot()
            self._cancel_control_timer()

            if final_alignment:
                self.get_logger().info(f"final yaw alignment done: {current_deg:.2f} deg")
                self._complete(True, "AMR navigation completed.")
            else:
                self.get_logger().info(f"first yaw alignment done: {current_deg:.2f} deg")
                self.state = "WAITING_BEFORE_APPROACH"
                self.delay_timer = self.create_timer(0.5, self.start_approach_once)
            return

        if abs_error_deg > 15.0:
            angular_speed = MAX_ANGULAR_SPEED
        elif abs_error_deg > 5.0:
            angular_speed = MEDIUM_ANGULAR_SPEED
        else:
            angular_speed = MIN_ANGULAR_SPEED

        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.angular.z = math.copysign(angular_speed, error)
        self.cmd_vel_pub.publish(cmd)

    def odom_callback(self, msg: Odometry) -> None:
        self.latest_odom_x = msg.pose.pose.position.x
        self.latest_odom_y = msg.pose.pose.position.y

    def start_approach_once(self) -> None:
        if self.state != "WAITING_BEFORE_APPROACH":
            return

        self._cancel_delay_timer()

        if self.latest_odom_x is None or self.latest_odom_y is None:
            self.get_logger().warning(f"waiting for {ODOM_TOPIC} data...")
            self.delay_timer = self.create_timer(0.5, self.start_approach_once)
            return

        self.approach_start_x = self.latest_odom_x
        self.approach_start_y = self.latest_odom_y
        self.last_progress_distance = 0.0
        self.last_progress_time_ns = self.get_clock().now().nanoseconds
        self.state = "APPROACHING"

        self.get_logger().info(
            f"starting fine approach: {self.goal.fine_distance:.2f} m"
        )
        self._restart_control_timer()

    def approach_robot(self) -> None:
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
            f"fine approach distance: {moved_distance:.3f} / "
            f"{self.goal.fine_distance:.3f} m",
            throttle_duration_sec=0.5,
        )

        if moved_distance >= self.goal.fine_distance:
            self.complete_approach(moved_distance, "target distance reached")
            return

        if moved_distance - self.last_progress_distance >= STALL_PROGRESS_EPSILON:
            self.last_progress_distance = moved_distance
            self.last_progress_time_ns = now_ns

        stalled_seconds = (now_ns - self.last_progress_time_ns) / 1_000_000_000
        if moved_distance >= STALL_MIN_DISTANCE and stalled_seconds >= STALL_TIMEOUT_SEC:
            self.get_logger().warning(
                f"no movement change for {STALL_TIMEOUT_SEC:.1f}s; "
                f"ending fine approach at {moved_distance:.3f} m"
            )
            self.complete_approach(moved_distance, "physical movement limit")
            return

        cmd = Twist()
        cmd.linear.x = FINE_LINEAR_SPEED
        cmd.angular.z = 0.0
        self.cmd_vel_pub.publish(cmd)

    def complete_approach(self, moved_distance: float, reason: str) -> None:
        self.stop_robot()
        self._cancel_control_timer()
        self.get_logger().info(f"fine approach done: {moved_distance:.3f} m ({reason})")

        self.state = "WAITING_BEFORE_FINAL_ALIGN"
        self.delay_timer = self.create_timer(0.5, self.start_final_alignment_once)

    def start_final_alignment_once(self) -> None:
        if self.state != "WAITING_BEFORE_FINAL_ALIGN":
            return

        self._cancel_delay_timer()
        self.state = "ALIGNING_FINAL"
        self.get_logger().info(
            f"final yaw alignment target: {self.goal.align_yaw_deg:.3f} deg"
        )
        self._restart_control_timer()

    def control_loop(self) -> None:
        if self.state == "ALIGNING_FIRST":
            self.align_robot(final_alignment=False)
        elif self.state == "APPROACHING":
            self.approach_robot()
        elif self.state == "ALIGNING_FINAL":
            self.align_robot(final_alignment=True)

    def stop_robot(self) -> None:
        stop = Twist()
        for _ in range(20):
            self.cmd_vel_pub.publish(stop)

    def cleanup(self) -> None:
        self.stop_robot()
        self._cancel_control_timer()
        self._cancel_delay_timer()

    def _restart_control_timer(self) -> None:
        self._cancel_control_timer()
        self.control_timer = self.create_timer(CONTROL_PERIOD, self.control_loop)

    def _cancel_control_timer(self) -> None:
        if self.control_timer is not None:
            self.control_timer.cancel()
            self.control_timer = None

    def _cancel_delay_timer(self) -> None:
        if self.delay_timer is not None:
            self.delay_timer.cancel()
            self.delay_timer = None

    def _complete(
        self,
        success: bool,
        message: str,
        moved_distance: float | None = None,
    ) -> None:
        if self.result_reported:
            return

        self.result_reported = True
        self.state = "DONE" if success else "FAILED"
        self.cleanup()

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

        if self.done_callback is not None:
            result = AmrNavigationResult(
                success=success,
                state=self.state,
                message=message,
                moved_distance=moved_distance,
            )
            self.done_callback(result)
