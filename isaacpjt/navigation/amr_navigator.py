#!/usr/bin/env python3
"""AMR navigation node for Nav2 movement, yaw alignment, and fine approach."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener


DEFAULT_GOAL_X = 3.779
DEFAULT_GOAL_Y = 4.773
DEFAULT_GOAL_YAW_DEG = 90.0
DEFAULT_FINE_DISTANCE = 0.80
DEFAULT_GOAL_FRAME = "map"
DEFAULT_ALIGN_FRAME = "map"
DEFAULT_BASE_FRAME = "base_link"
DEFAULT_NAV_READY_TIMEOUT_SEC = 15.0

ODOM_TOPIC = "/chassis/odom"
AMCL_POSE_TOPIC = "/amcl_pose"
CLOCK_TOPIC = "/clock"
MAP_TOPIC = "/map"
FRONT_SCAN_TOPIC = "/front_2d_lidar/scan"
SCAN_TOPIC = "/scan"
CMD_VEL_TOPIC = "/cmd_vel"
NAV_ACTION_NAME = "/navigate_to_pose"
NAV2_LIFECYCLE_NODES = (
    "bt_navigator",
    "planner_server",
    "controller_server",
)

MAX_ANGULAR_SPEED = 0.70
MEDIUM_ANGULAR_SPEED = 0.35
MIN_ANGULAR_SPEED = 0.15
YAW_TOLERANCE_DEG = 1.0
NAV2_NEAR_GOAL_SUCCESS_TOLERANCE = 0.20

FINE_LINEAR_SPEED = 0.10
STALL_TIMEOUT_SEC = 2.0
STALL_PROGRESS_EPSILON = 0.002
STALL_MIN_DISTANCE = 0.03

CONTROL_PERIOD = 0.05
TF_LOOKUP_TIMEOUT_SEC = 0.10


@dataclass
class AmrGoal:
    """Nav2 destination and post-goal alignment settings."""

    goal_x: float = DEFAULT_GOAL_X
    goal_y: float = DEFAULT_GOAL_Y
    goal_yaw_deg: float = DEFAULT_GOAL_YAW_DEG
    align_yaw_deg: float | None = None
    fine_distance: float = DEFAULT_FINE_DISTANCE
    goal_frame: str = DEFAULT_GOAL_FRAME
    align_frame: str = DEFAULT_ALIGN_FRAME
    base_frame: str = DEFAULT_BASE_FRAME
    use_odom_yaw_fallback: bool = True
    nav_ready_timeout_sec: float = DEFAULT_NAV_READY_TIMEOUT_SEC
    require_nav2_lifecycle: bool = False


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


def yaw_from_quaternion(q) -> float:
    sin_yaw = 2.0 * (q.w * q.z + q.x * q.y)
    cos_yaw = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(sin_yaw, cos_yaw)


def set_yaw_on_quaternion(q, yaw_rad: float) -> None:
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw_rad / 2.0)
    q.w = math.cos(yaw_rad / 2.0)


class AmrNavigator(Node):
    """Nav2 goal sender with yaw alignment and odom-based fine approach."""

    def __init__(self, node_name: str = "amr_navigator") -> None:
        super().__init__(
            node_name,
            automatically_declare_parameters_from_overrides=True,
        )
        if not self.has_parameter("use_sim_time"):
            self.declare_parameter("use_sim_time", True)
        self.set_parameters(
            [Parameter("use_sim_time", Parameter.Type.BOOL, True)]
        )

        self.nav_client = ActionClient(self, NavigateToPose, NAV_ACTION_NAME)
        self.cmd_vel_pub = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)
        self.lifecycle_clients = {
            name: self.create_client(GetState, f"/{name}/get_state")
            for name in NAV2_LIFECYCLE_NODES
        }
        self.odom_sub = self.create_subscription(
            Odometry,
            ODOM_TOPIC,
            self.odom_callback,
            10,
        )
        self.amcl_pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            AMCL_POSE_TOPIC,
            self.amcl_pose_callback,
            10,
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.goal = AmrGoal()
        self.done_callback: AmrDoneCallback | None = None
        self.result_reported = False
        self.navigation_run_id = 0
        self.cancelled_navigation_run_ids: set[int] = set()

        self.state = "IDLE"
        self.goal_handle = None
        self.control_timer = None
        self.delay_timer = None
        self.scan_relay_pub = None
        self.scan_relay_sub = None
        self.scan_relay_count = 0

        self.target_align_yaw = math.radians(self._resolved_align_yaw_deg())
        self.latest_odom_x: float | None = None
        self.latest_odom_y: float | None = None
        self.latest_odom_yaw: float | None = None
        self.latest_amcl_x: float | None = None
        self.latest_amcl_y: float | None = None
        self.latest_amcl_yaw: float | None = None
        self.last_nav_distance_remaining: float | None = None
        self.approach_start_x: float | None = None
        self.approach_start_y: float | None = None
        self.last_progress_distance = 0.0
        self.last_progress_time_ns = 0

    def start(
        self,
        goal: AmrGoal | None = None,
        on_done: AmrDoneCallback | None = None,
    ) -> None:
        """Start Nav2 movement, align, approach, then align again."""
        self.navigation_run_id += 1
        run_id = self.navigation_run_id
        self.goal = goal or AmrGoal()
        self.done_callback = on_done
        self.result_reported = False
        self.last_nav_distance_remaining = None
        self.target_align_yaw = math.radians(self._resolved_align_yaw_deg())

        self.get_logger().info(
            "Nav2 move -> yaw align -> "
            f"{self.goal.fine_distance * 100:.0f}cm approach -> yaw align"
        )
        self._maybe_enable_front_scan_relay()
        self.get_logger().info(
            "AMR frames: "
            f"goal={self.goal.goal_frame}, "
            f"align={self.goal.align_frame}, "
            f"base={self.goal.base_frame}, "
            f"odom_yaw_fallback={self.goal.use_odom_yaw_fallback}, "
            f"require_nav2_lifecycle={self.goal.require_nav2_lifecycle}"
        )
        self.get_logger().info(
            "AMR initial pose publishing disabled; use RViz 2D Pose Estimate."
        )
        self.get_logger().info(f"waiting for {NAV_ACTION_NAME} server...")

        if not self.nav_client.wait_for_server(timeout_sec=10.0):
            self._complete(False, "Nav2 action server was not found.")
            return

        self._maybe_enable_front_scan_relay()

        if not self.wait_for_nav2_ready(self.goal.nav_ready_timeout_sec):
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = self.goal.goal_frame
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(self.goal.goal_x)
        goal_msg.pose.pose.position.y = float(self.goal.goal_y)
        goal_msg.pose.pose.position.z = 0.0

        yaw_rad = math.radians(self.goal.goal_yaw_deg)
        goal_msg.pose.pose.orientation.x = 0.0
        goal_msg.pose.pose.orientation.y = 0.0
        set_yaw_on_quaternion(goal_msg.pose.pose.orientation, yaw_rad)

        self.get_logger().info(
            "\n"
            "========== Nav2 goal ==========\n"
            f"frame   = {self.goal.goal_frame}\n"
            f"x       = {self.goal.goal_x:.3f}\n"
            f"y       = {self.goal.goal_y:.3f}\n"
            f"yaw deg = {self.goal.goal_yaw_deg:.3f}\n"
            "==============================="
        )

        self.state = "NAVIGATING"
        future = self.nav_client.send_goal_async(
            goal_msg,
            feedback_callback=lambda feedback_msg: self.nav_feedback_callback(
                feedback_msg,
                run_id,
            ),
        )
        future.add_done_callback(
            lambda response_future: self.nav_goal_response_callback(
                response_future,
                run_id,
            )
        )

    def _resolved_align_yaw_deg(self) -> float:
        if self.goal.align_yaw_deg is None:
            return float(self.goal.goal_yaw_deg)
        return float(self.goal.align_yaw_deg)

    def start_yaw_turn(
        self,
        delta_yaw_deg: float,
        on_done: AmrDoneCallback | None = None,
    ) -> None:
        """Rotate in place by delta_yaw_deg using the existing yaw align loop."""
        self.navigation_run_id += 1
        self.goal = AmrGoal(
            align_frame=self.goal.align_frame,
            base_frame=self.goal.base_frame,
            use_odom_yaw_fallback=self.goal.use_odom_yaw_fallback,
        )
        self.done_callback = on_done
        self.result_reported = False
        self.last_nav_distance_remaining = None

        current_yaw = self.get_current_yaw()
        if current_yaw is None:
            self._complete(False, "current yaw is unavailable before recovery turn")
            return

        target_yaw = normalize_angle(current_yaw + math.radians(delta_yaw_deg))
        self.goal.goal_yaw_deg = math.degrees(target_yaw)
        self.goal.align_yaw_deg = math.degrees(target_yaw)
        self.target_align_yaw = target_yaw

        self.get_logger().warning(
            f"starting recovery yaw turn: delta={delta_yaw_deg:.1f} deg, "
            f"target={math.degrees(target_yaw):.1f} deg"
        )
        self.state = "ALIGNING_FINAL"
        self._restart_control_timer()

    def _is_current_navigation_run(self, run_id: int | None) -> bool:
        return run_id is None or run_id == self.navigation_run_id

    def nav_goal_response_callback(self, future, run_id: int | None = None) -> None:
        if run_id in self.cancelled_navigation_run_ids:
            try:
                stale_goal_handle = future.result()
            except Exception as error:
                self.get_logger().warning(
                    f"failed to receive cancelled Nav2 goal handle: {error}"
                )
            else:
                self._cancel_goal_handle(stale_goal_handle)
            self.cancelled_navigation_run_ids.discard(run_id)
            return

        if not self._is_current_navigation_run(run_id):
            return

        try:
            self.goal_handle = future.result()
        except Exception as error:
            self._complete(False, f"failed to send Nav2 goal: {error}")
            return

        if not self._is_current_navigation_run(run_id):
            return

        if not self.goal_handle.accepted:
            self._complete(False, "Nav2 rejected the goal.")
            return

        self.get_logger().info("Nav2 goal accepted.")
        result_future = self.goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda nav_result_future: self.nav_result_callback(
                nav_result_future,
                run_id,
            )
        )

    def nav_feedback_callback(self, feedback_msg, run_id: int | None = None) -> None:
        if not self._is_current_navigation_run(run_id):
            return

        if self.state != "NAVIGATING":
            return

        distance = feedback_msg.feedback.distance_remaining
        self.last_nav_distance_remaining = float(distance)
        pose_distance = self._distance_to_goal_from_pose()
        pose_note = (
            f"; pose distance to goal: {pose_distance:.3f} m"
            if pose_distance is not None
            else "; pose distance to goal: unavailable"
        )
        self.get_logger().info(
            f"Nav2 feedback distance_remaining: {distance:.3f} m{pose_note}",
            throttle_duration_sec=1.0,
        )

    def nav_result_callback(self, future, run_id: int | None = None) -> None:
        if not self._is_current_navigation_run(run_id):
            return

        try:
            wrapped_result = future.result()
        except Exception as error:
            self._complete(False, f"failed to receive Nav2 result: {error}")
            return

        if wrapped_result.status != GoalStatus.STATUS_SUCCEEDED:
            if self._nav2_result_is_close_enough_to_goal(wrapped_result.status):
                self.get_logger().warning(
                    "Nav2 reported status "
                    f"{wrapped_result.status}, but the robot is already "
                    "close enough to the requested goal; continuing to yaw alignment."
                )
                self._start_post_nav_alignment()
                return
            self._complete(False, f"Nav2 failed with status: {wrapped_result.status}")
            return

        self._start_post_nav_alignment()

    def _start_post_nav_alignment(self) -> None:
        self.get_logger().info("Nav2 destination reached.")
        self.stop_robot()

        self.state = "WAITING_BEFORE_ALIGN"
        self.delay_timer = self.create_timer(1.0, self.start_alignment_once)

    def _nav2_result_is_close_enough_to_goal(self, status: int) -> bool:
        if status != GoalStatus.STATUS_ABORTED:
            return False

        distance_to_goal = self._distance_to_goal_from_pose()
        if distance_to_goal is None:
            if (
                self.last_nav_distance_remaining is not None
                and self.last_nav_distance_remaining <= 0.05
            ):
                self.get_logger().warning(
                    "Nav2 aborted with distance_remaining near zero, but no "
                    "current pose was available for goal-distance validation; "
                    "treating the navigation as failed."
                )
            return False

        if distance_to_goal <= NAV2_NEAR_GOAL_SUCCESS_TOLERANCE:
            self.get_logger().warning(
                f"current pose is {distance_to_goal:.3f} m from goal after "
                f"Nav2 status {status}; treating destination as reached"
            )
            return True

        if (
            self.last_nav_distance_remaining is not None
            and self.last_nav_distance_remaining <= 0.05
        ):
            self.get_logger().warning(
                "Nav2 aborted with distance_remaining near zero, but current "
                f"pose is {distance_to_goal:.3f} m from the goal; treating the "
                "navigation as failed."
            )

        return False

    def _distance_to_goal_from_pose(self) -> float | None:
        position = self._get_position_in_frame(self.goal.goal_frame)
        if position is None:
            return None

        return math.hypot(
            position[0] - self.goal.goal_x,
            position[1] - self.goal.goal_y,
        )

    def _cancel_goal_handle(self, goal_handle) -> None:
        if goal_handle is None:
            return

        try:
            goal_handle.cancel_goal_async()
        except Exception as error:
            self.get_logger().warning(f"failed to cancel Nav2 goal: {error}")

    def cancel_current_goal(self) -> None:
        current_run_id = self.navigation_run_id
        if current_run_id > 0:
            self.cancelled_navigation_run_ids.add(current_run_id)

        self.navigation_run_id += 1
        goal_handle = self.goal_handle
        self.goal_handle = None
        self.done_callback = None
        self.result_reported = True

        if goal_handle is not None:
            self._cancel_goal_handle(goal_handle)
            self.cancelled_navigation_run_ids.discard(current_run_id)

        self.cleanup()
        self.state = "CANCELLED"

    def start_alignment_once(self) -> None:
        if self.state != "WAITING_BEFORE_ALIGN":
            return

        self._cancel_delay_timer()
        self.state = "ALIGNING_FIRST"
        self.get_logger().info(
            f"first yaw alignment target: {self._resolved_align_yaw_deg():.3f} deg"
        )
        self._restart_control_timer()

    def before_fine_approach(self) -> bool:
        """Hook for callers that need a synchronous check before fine approach."""
        return True

    def get_current_yaw(self) -> float | None:
        try:
            transform = self.tf_buffer.lookup_transform(
                self.goal.align_frame,
                self.goal.base_frame,
                Time(),
                timeout=Duration(seconds=TF_LOOKUP_TIMEOUT_SEC),
            )
        except TransformException as error:
            fallback_yaw, fallback_source = self._get_fallback_yaw()
            if self.goal.use_odom_yaw_fallback and fallback_yaw is not None:
                self.get_logger().warning(
                    f"waiting for {self.goal.align_frame} -> "
                    f"{self.goal.base_frame} TF: {error}; "
                    f"using {fallback_source} yaw fallback",
                    throttle_duration_sec=1.0,
                )
                return fallback_yaw

            fallback_note = (
                f"; no {ODOM_TOPIC} or {AMCL_POSE_TOPIC} yaw fallback received yet"
                if self.goal.use_odom_yaw_fallback
                else ""
            )
            self.get_logger().warning(
                f"waiting for {self.goal.align_frame} -> "
                f"{self.goal.base_frame} TF: {error}{fallback_note}",
                throttle_duration_sec=1.0,
            )
            return None

        return yaw_from_quaternion(transform.transform.rotation)

    def wait_for_nav2_ready(
        self,
        timeout_sec: float,
        require_pose_source: bool = True,
    ) -> bool:
        """Wait for Nav2 lifecycle, map/time, and a current pose source."""
        if timeout_sec <= 0.0:
            return True

        deadline = time.monotonic() + timeout_sec
        last_blockers: list[str] = []

        while time.monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            blockers = self._nav2_readiness_blockers(
                require_pose_source=require_pose_source
            )
            if not blockers:
                self.get_logger().info("Nav2 readiness check passed.")
                return True

            last_blockers = blockers
            self.get_logger().warning(
                "waiting for Nav2 readiness: " + "; ".join(blockers),
                throttle_duration_sec=1.0,
            )

        details = "; ".join(last_blockers) if last_blockers else "timeout"
        self._complete(False, f"Nav2 is not ready before sending goal: {details}")
        return False

    def _nav2_readiness_blockers(
        self,
        require_pose_source: bool = True,
    ) -> list[str]:
        blockers: list[str] = []

        for topic in (CLOCK_TOPIC, MAP_TOPIC):
            if not self._topic_has_publisher(topic):
                blockers.append(f"{topic} has no publisher")

        lifecycle_states = self._get_lifecycle_states()
        inactive_nodes = [
            name
            for name, state in lifecycle_states.items()
            if state is not None and state != "active"
        ]
        missing_lifecycle = [
            name for name, state in lifecycle_states.items() if state is None
        ]

        if inactive_nodes:
            detail = ", ".join(
                f"{name}={lifecycle_states[name]}" for name in inactive_nodes
            )
            blockers.append(f"Nav2 lifecycle inactive ({detail})")
        if missing_lifecycle:
            detail = ", ".join(missing_lifecycle)
            if self.goal.require_nav2_lifecycle:
                blockers.append(f"Nav2 lifecycle state unavailable ({detail})")
            else:
                self.get_logger().warning(
                    "Nav2 lifecycle state unavailable ("
                    f"{detail}); continuing because {NAV_ACTION_NAME} "
                    "action server is available",
                    throttle_duration_sec=2.0,
                )

        if require_pose_source and not self._has_pose_source():
            blockers.append(
                f"no {self.goal.align_frame}->{self.goal.base_frame} TF "
                f"or {AMCL_POSE_TOPIC} or {ODOM_TOPIC} pose yet"
            )

        return blockers

    def _topic_has_publisher(self, topic_name: str) -> bool:
        return bool(self.get_publishers_info_by_topic(topic_name))

    def _maybe_enable_front_scan_relay(self) -> None:
        if self.scan_relay_pub is not None:
            return
        if self._topic_has_publisher(SCAN_TOPIC):
            return
        if not self._topic_has_publisher(FRONT_SCAN_TOPIC):
            self.get_logger().warning(
                f"{SCAN_TOPIC} has no publisher and {FRONT_SCAN_TOPIC} "
                "is not visible yet; AMCL may not localize.",
                throttle_duration_sec=5.0,
            )
            return

        self.scan_relay_pub = self.create_publisher(
            LaserScan,
            SCAN_TOPIC,
            qos_profile_sensor_data,
        )
        self.scan_relay_sub = self.create_subscription(
            LaserScan,
            FRONT_SCAN_TOPIC,
            self.scan_relay_callback,
            qos_profile_sensor_data,
        )
        self.get_logger().info(
            f"enabled fallback LaserScan relay: {FRONT_SCAN_TOPIC} -> {SCAN_TOPIC}"
        )

    def scan_relay_callback(self, msg: LaserScan) -> None:
        if self.scan_relay_pub is None:
            return

        self.scan_relay_pub.publish(msg)
        self.scan_relay_count += 1
        if self.scan_relay_count == 1:
            self.get_logger().info(
                f"relaying LaserScan for AMCL: {FRONT_SCAN_TOPIC} -> {SCAN_TOPIC}"
            )

    def _get_lifecycle_states(self) -> dict[str, str | None]:
        states: dict[str, str | None] = {}

        for name, client in self.lifecycle_clients.items():
            if not client.wait_for_service(timeout_sec=0.05):
                states[name] = None
                continue

            future = client.call_async(GetState.Request())
            rclpy.spin_until_future_complete(self, future, timeout_sec=0.2)
            if future.done() and future.result() is not None:
                states[name] = future.result().current_state.label
            else:
                states[name] = None

        return states

    def _has_pose_source(self) -> bool:
        if self._get_fallback_yaw()[0] is not None and self._get_fallback_position():
            return True

        try:
            self.tf_buffer.lookup_transform(
                self.goal.align_frame,
                self.goal.base_frame,
                Time(),
                timeout=Duration(seconds=0.01),
            )
        except TransformException:
            return False

        return True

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
            f"target={self._resolved_align_yaw_deg():.2f}, "
            f"error={error_deg:.2f} deg",
            throttle_duration_sec=0.25,
        )

        if abs_error_deg <= YAW_TOLERANCE_DEG:
            self.stop_robot()
            self._cancel_control_timer()
            if final_alignment:
                self.get_logger().info(
                    f"final yaw alignment done: {current_deg:.2f} deg"
                )
                self._complete(True, "AMR navigation completed.")
            else:
                self.get_logger().info(
                    f"first yaw alignment done: {current_deg:.2f} deg"
                )
                self.state = "WAITING_BEFORE_APPROACH"
                try:
                    if not self.before_fine_approach():
                        return
                except Exception as error:
                    self.get_logger().error(
                        f"before_fine_approach hook failed: {error}"
                    )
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
        self.latest_odom_yaw = yaw_from_quaternion(msg.pose.pose.orientation)

    def amcl_pose_callback(self, msg: PoseWithCovarianceStamped) -> None:
        self.latest_amcl_x = msg.pose.pose.position.x
        self.latest_amcl_y = msg.pose.pose.position.y
        self.latest_amcl_yaw = yaw_from_quaternion(msg.pose.pose.orientation)

    def _get_fallback_yaw(self) -> tuple[float | None, str | None]:
        if not self.goal.use_odom_yaw_fallback:
            return None, None

        if self.goal.align_frame == "map" and self.latest_amcl_yaw is not None:
            return self.latest_amcl_yaw, AMCL_POSE_TOPIC
        if self.latest_odom_yaw is not None:
            return self.latest_odom_yaw, ODOM_TOPIC
        if self.latest_amcl_yaw is not None:
            return self.latest_amcl_yaw, AMCL_POSE_TOPIC
        return None, None

    def _get_fallback_position(self) -> tuple[float, float] | None:
        if self.latest_odom_x is not None and self.latest_odom_y is not None:
            return self.latest_odom_x, self.latest_odom_y
        if self.latest_amcl_x is not None and self.latest_amcl_y is not None:
            return self.latest_amcl_x, self.latest_amcl_y
        return None

    def _get_position_in_frame(self, frame: str) -> tuple[float, float] | None:
        normalized_frame = frame.strip().lstrip("/")

        if normalized_frame == "map":
            if self.latest_amcl_x is not None and self.latest_amcl_y is not None:
                return self.latest_amcl_x, self.latest_amcl_y
            return self._lookup_current_position(frame)

        if normalized_frame == "odom":
            if self.latest_odom_x is not None and self.latest_odom_y is not None:
                return self.latest_odom_x, self.latest_odom_y
            return self._lookup_current_position(frame)

        return self._lookup_current_position(frame) or self._get_fallback_position()

    def _lookup_current_position(self, frame: str) -> tuple[float, float] | None:
        try:
            transform = self.tf_buffer.lookup_transform(
                frame,
                self.goal.base_frame,
                Time(),
                timeout=Duration(seconds=0.01),
            )
        except TransformException:
            return None

        return (
            transform.transform.translation.x,
            transform.transform.translation.y,
        )

    def start_approach_once(self) -> None:
        if self.state != "WAITING_BEFORE_APPROACH":
            return

        self._cancel_delay_timer()

        if self.goal.fine_distance <= 0.0:
            self.complete_approach(0.0, "fine approach disabled")
            return

        position = self._get_fallback_position()
        if position is None:
            self.get_logger().warning(
                f"waiting for {ODOM_TOPIC} or {AMCL_POSE_TOPIC} position data..."
            )
            self.delay_timer = self.create_timer(0.5, self.start_approach_once)
            return

        self.approach_start_x = position[0]
        self.approach_start_y = position[1]
        self.last_progress_distance = 0.0
        self.last_progress_time_ns = self.get_clock().now().nanoseconds
        self.state = "APPROACHING"

        self.get_logger().info(
            f"starting fine approach: {self.goal.fine_distance:.2f} m"
        )
        self._restart_control_timer()

    def approach_robot(self) -> None:
        position = self._get_fallback_position()
        if (
            position is None
            or self.approach_start_x is None
            or self.approach_start_y is None
        ):
            return

        moved_distance = math.hypot(
            position[0] - self.approach_start_x,
            position[1] - self.approach_start_y,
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
            f"final yaw alignment target: {self._resolved_align_yaw_deg():.3f} deg"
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
        if not rclpy.ok():
            return

        stop = Twist()
        for _ in range(20):
            try:
                self.cmd_vel_pub.publish(stop)
            except Exception:
                return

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
