#!/usr/bin/env python3
"""Run AMR route plans from Streamlit order UI requests.

The Streamlit UI writes /tmp/mobile_manipulator_order.json when the user
presses the final order button. This runner watches that file and also accepts
the same payload on /order_request. Orders may contain route_plan.steps, where
move steps are executed through AmrNavigator and pick steps are simulated as a
status transition for this UI test phase.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import uuid

import rclpy
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String
from geometry_msgs.msg import Twist

from navigation import AmrGoal, AmrNavigationResult, AmrNavigator


DEFAULT_ORDER_FILE = Path("/tmp/mobile_manipulator_order.json")
DEFAULT_STATUS_FILE = Path("/tmp/mobile_manipulator_order_status.json")
DEFAULT_VISION_REQUEST_FILE = Path("/tmp/mobile_manipulator_vision_request.json")
DEFAULT_M0609_COMMAND_FILE = Path("/tmp/m0609_pick_load_command.json")
DEFAULT_M0609_STATUS_FILE = Path("/tmp/m0609_pick_load_status.json")
DEFAULT_ORDER_TOPIC = "/order_request"
DEFAULT_VISION_REQUEST_TOPIC = "/vision_request"
DEFAULT_VISION_RESULT_OUTPUT_DIR = Path(
    os.environ.get(
        "VISION_RESULT_OUTPUT_DIR",
        str(Path(__file__).resolve().parent / "vision" / "vlm_test"),
    )
)
DEFAULT_SAVE_VISION_RESULT = os.environ.get("SAVE_VISION_RESULT", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
DEFAULT_VISION_RESULT_OVERLAY_MODE = os.environ.get(
    "VISION_RESULT_OVERLAY_MODE",
    "highest-confidence",
)
DEFAULT_VISION_COMPARE_CLASSES = [
    item.strip()
    for item in os.environ.get("VISION_COMPARE_CLASSES", "box").split(",")
    if item.strip()
]
DEFAULT_VISION_COMPARE_CAMERA_POSE_SOURCE = os.environ.get(
    "VISION_COMPARE_CAMERA_POSE_SOURCE",
    "auto",
)
DEFAULT_VISION_COMPARE_TIMEOUT_SEC = float(
    os.environ.get("VISION_COMPARE_TIMEOUT_SEC", "8.0")
)
DEFAULT_VISION_COMPARE_WARMUP_SEC = float(
    os.environ.get("VISION_COMPARE_WARMUP_SEC", "0.5")
)
DEFAULT_VISION_COMPARE_LOOKUP_TIMEOUT_SEC = float(
    os.environ.get("VISION_COMPARE_LOOKUP_TIMEOUT_SEC", "0.3")
)
DEFAULT_VISION_DEBUG_REPORT = os.environ.get("VISION_DEBUG_REPORT", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
DEFAULT_PICK_DELAY_SEC = 1.0
DEFAULT_M0609_POLL_SEC = 0.20
DEFAULT_PICK_CLOSE_TIMEOUT_SEC = 180.0
DEFAULT_JOINT_COMMAND_TIMEOUT_SEC = 90.0
DEFAULT_MOVE_ONLY_TIMEOUT_SEC = 120.0
DEFAULT_RETURN_MOVE_MAX_STEPS = int(
    os.environ.get("M0609_RETURN_MOVE_MAX_STEPS", "2400")
)
DEFAULT_GRIPPER_COMMAND_TIMEOUT_SEC = 45.0
DEFAULT_WAITING_COMMAND_DONE_GRACE_SEC = float(
    os.environ.get("M0609_WAITING_COMMAND_DONE_GRACE_SEC", "2.0")
)
PICK_LIFT_JOINTS_DEG = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
PICK_TRANSFER_JOINTS_DEG = [180.0, 60.0, 60.0, 0.0, 60.0, 90.0]
PICK_RETURN_JOINTS_DEG = PICK_LIFT_JOINTS_DEG
RELEASE_GRIPPER_WIDTH_MM = 110.0
HOME_FINE_DISTANCE_M = 0.0
PICK_GRIPPER_CONTACT_MARGIN_M = float(
    os.environ.get("PICK_GRIPPER_CONTACT_MARGIN_M", "0.010")
)

# 교안 방식 반영:
# M0609 쪽 PickPlaceController가 pick -> grip -> lift -> place -> release를
# 한 번의 coord_only 명령 안에서 연속 처리하게 한다.
DEFAULT_PICK_PLACE_TIMEOUT_SEC = float(
    os.environ.get("DEFAULT_PICK_PLACE_TIMEOUT_SEC", "300.0")
)
PICK_PLACE_GRIPPER_CLOSE_JOINT = float(
    os.environ.get("PICK_PLACE_GRIPPER_CLOSE_JOINT", "0.58")
)

# tray drop 좌표는 다음 순서로 사용한다.
# 1) pick step 내부 tray_drop / tray_drop_position / placing_position 등
# 2) 환경변수 M0609_TRAY_DROP_POSITION="x,y,z"
M0609_TRAY_DROP_POSITION_ENV = os.environ.get(
    "M0609_TRAY_DROP_POSITION",
    "-3.964184293248447,10.206731773423284,0.20691299306309352",
).strip()

# 피킹/트렁크 적재 완료 후 초기 위치로 복귀하기 전에,
# 선반/트레이 간섭을 피하기 위해 AMR 기준 뒤로 살짝 빠지는 거리.
PRE_HOME_BACKUP_DISTANCE_M = 3.50
PRE_HOME_BACKUP_SPEED_MPS = 0.30
PRE_HOME_BACKUP_PERIOD_SEC = 0.05
PRE_HOME_BACKUP_CMD_VEL_TOPIC = "/cmd_vel"

# 후진 완료 후, 초기 위치 복귀 Nav2 goal을 보내기 전에
# AMR 기준 오른쪽으로 90도 회전해서 트레이가 선반에 걸리지 않게 한다.
# ROS/Nav2 yaw 기준 오른쪽/시계방향 회전은 보통 -90도이다.
PRE_HOME_RIGHT_TURN_DEG = -90.0

HOME_RECOVERY_TURN_DEG = 180.0
MAX_HOME_RECOVERY_ATTEMPTS = 1
RETURN_HOME_COMMAND = "return_home"
MANUAL_MOVE_COMMAND = "manual_move"
HOME_STATION_IDS = {"home", "initial_position"}


NAV_STATE_TO_UI_STATE = {
    "NAVIGATING": ("navigating", "AMR이 상품 위치로 이동 중입니다."),
    "WAITING_BEFORE_ALIGN": ("docking", "AMR이 목표 지점에서 정렬을 준비 중입니다."),
    "ALIGNING_FIRST": ("docking", "AMR이 목표 지점에서 정렬 중입니다."),
    "WAITING_BEFORE_APPROACH": ("docking", "AMR이 미세 접근을 준비 중입니다."),
    "APPROACHING": ("docking", "AMR이 상품 위치로 미세 접근 중입니다."),
    "WAITING_BEFORE_FINAL_ALIGN": ("docking", "AMR이 최종 정렬을 준비 중입니다."),
    "ALIGNING_FINAL": ("docking", "AMR이 최종 정렬 중입니다."),
}


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(
        f".{path.name}.{os.getpid()}.{datetime.now().timestamp():.6f}.tmp"
    )
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp_path, path)


def read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return None

    return data if isinstance(data, dict) else None


def _float_from_dict(data: dict[str, Any], key: str, label: str) -> float:
    if key not in data:
        raise ValueError(f"{label} is missing required key: {key}")
    return float(data[key])


def _bool_value(value: Any, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{label} must be a boolean value")


def make_command_id(prefix: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{prefix}_{timestamp}_{suffix}"


def safe_filename_part(value: Any, fallback: str = "value") -> str:
    text = "".join(
        char if char.isalnum() or char in {"-", "_", "."} else "_"
        for char in str(value)
    ).strip("._-")
    return text or fallback


def _position_list_from_dict(data: dict[str, Any], label: str) -> list[float]:
    return [
        _float_from_dict(data, "x", label),
        _float_from_dict(data, "y", label),
        _float_from_dict(data, "z", label),
    ]


def pick_position_from_step(step: dict[str, Any]) -> list[float]:
    position = step.get("pick_position")
    if isinstance(position, dict):
        return _position_list_from_dict(position, "pick_position")

    pick_target = step.get("pick_target")
    if isinstance(pick_target, dict):
        target_position = pick_target.get("position")
        if isinstance(target_position, dict):
            return _position_list_from_dict(target_position, "pick_target.position")

    raise ValueError(f"{step_label(step)} pick step has no pick_position")


def pick_frame_from_step(step: dict[str, Any]) -> str:
    pick_target = step.get("pick_target")
    if isinstance(pick_target, dict) and pick_target.get("frame"):
        return str(pick_target.get("frame"))
    return str(step.get("pick_frame") or "world")


def gripper_width_m_from_step(step: dict[str, Any]) -> float:
    if step.get("gripper_width_m") is not None:
        return float(step["gripper_width_m"])

    pick_target = step.get("pick_target")
    if isinstance(pick_target, dict) and pick_target.get("gripper_width_m") is not None:
        return float(pick_target["gripper_width_m"])

    return 0.05


def pick_close_width_m_from_step(step: dict[str, Any]) -> tuple[float, float]:
    object_width_m = gripper_width_m_from_step(step)
    close_width_m = max(0.0, object_width_m - PICK_GRIPPER_CONTACT_MARGIN_M)
    return object_width_m, close_width_m


def _vec3_from_any(value: Any, label: str) -> list[float]:
    """Parse xyz from dict/list/tuple/string."""
    if isinstance(value, dict):
        return [
            _float_from_dict(value, "x", label),
            _float_from_dict(value, "y", label),
            _float_from_dict(value, "z", label),
        ]

    if isinstance(value, (list, tuple)) and len(value) == 3:
        return [float(value[0]), float(value[1]), float(value[2])]

    if isinstance(value, str):
        raw = (
            value.strip()
            .replace("[", "")
            .replace("]", "")
            .replace("(", "")
            .replace(")", "")
            .replace(";", ",")
            .replace(" ", ",")
        )
        parts = [part for part in raw.split(",") if part]
        if len(parts) == 3:
            return [float(parts[0]), float(parts[1]), float(parts[2])]

    raise ValueError(f"{label} must be xyz dict/list/string")


def _vec3_from_any_with_default_z(
    value: Any,
    label: str,
    default_z: float,
) -> list[float]:
    """Parse xyz, allowing dict/list/string xy and filling z from default_z."""
    if isinstance(value, dict):
        return [
            _float_from_dict(value, "x", label),
            _float_from_dict(value, "y", label),
            float(value.get("z", default_z)),
        ]

    if isinstance(value, (list, tuple)) and len(value) in {2, 3}:
        z_value = value[2] if len(value) == 3 else default_z
        return [float(value[0]), float(value[1]), float(z_value)]

    if isinstance(value, str):
        raw = (
            value.strip()
            .replace("[", "")
            .replace("]", "")
            .replace("(", "")
            .replace(")", "")
            .replace(";", ",")
            .replace(" ", ",")
        )
        parts = [part for part in raw.split(",") if part]
        if len(parts) in {2, 3}:
            z_value = parts[2] if len(parts) == 3 else default_z
            return [float(parts[0]), float(parts[1]), float(z_value)]

    raise ValueError(f"{label} must be xy/xyz dict/list/string")


def tray_drop_position_from_step(step: dict[str, Any]) -> list[float]:
    """Return tray/drop position for one continuous PickPlaceController command.

    This intentionally does not change AMR movements. It only supplies the
    placing_position for the M0609 PickPlaceController-style command.
    """
    keys = (
        "tray_drop_position",
        "tray_drop",
        "drop_position",
        "placing_position",
        "place_position",
        "goal_position",
        "end",
    )

    candidates: list[tuple[dict[str, Any], str]] = [(step, "pick step")]
    pick_target = step.get("pick_target")
    if isinstance(pick_target, dict):
        candidates.append((pick_target, "pick_target"))

    for mapping, source_label in candidates:
        for key in keys:
            if key in mapping and mapping[key] is not None:
                return _vec3_from_any(mapping[key], f"{source_label}.{key}")

    if M0609_TRAY_DROP_POSITION_ENV:
        return _vec3_from_any(
            M0609_TRAY_DROP_POSITION_ENV,
            "M0609_TRAY_DROP_POSITION",
        )

    raise ValueError(
        "교안 방식 PickPlaceController 명령에는 tray/drop 좌표가 필요합니다. "
        "환경변수 M0609_TRAY_DROP_POSITION='x,y,z'를 지정하거나, "
        "주문 pick step/pick_target에 tray_drop_position 또는 placing_position을 넣어주세요."
    )


def pre_place_position_from_step(
    step: dict[str, Any],
    placing_position: list[float],
) -> list[float] | None:
    keys = (
        "pre_place_position",
        "place_waypoint_position",
        "place_via_position",
        "via_position",
    )
    default_z = float(placing_position[2])
    candidates: list[tuple[dict[str, Any], str]] = [(step, "pick step")]
    pick_target = step.get("pick_target")
    if isinstance(pick_target, dict):
        candidates.append((pick_target, "pick_target"))

    for mapping, source_label in candidates:
        for key in keys:
            if key in mapping and mapping[key] is not None:
                return _vec3_from_any_with_default_z(
                    mapping[key],
                    f"{source_label}.{key}",
                    default_z,
                )

    return None


def is_m0609_success_state(state: str, expected: set[str]) -> bool:
    return state in expected


def is_m0609_error_state(state: str) -> bool:
    return state.endswith("_error") or state in {
        "error",
        "failed",
        "command_error",
    }


def build_amr_goal_from_goal_data(
    goal_data: dict[str, Any],
    label: str,
) -> AmrGoal:
    yaw_deg = float(goal_data.get("yaw_deg", goal_data.get("yaw", 0.0)))
    goal = AmrGoal(
        goal_x=_float_from_dict(goal_data, "x", label),
        goal_y=_float_from_dict(goal_data, "y", label),
        goal_yaw_deg=yaw_deg,
        align_yaw_deg=float(goal_data.get("align_yaw_deg", yaw_deg)),
    )

    if "fine_distance_m" in goal_data:
        goal.fine_distance = float(goal_data["fine_distance_m"])
    elif "fine_distance" in goal_data:
        goal.fine_distance = float(goal_data["fine_distance"])

    if "goal_frame" in goal_data:
        goal.goal_frame = str(goal_data["goal_frame"])
    if "align_frame" in goal_data:
        goal.align_frame = str(goal_data["align_frame"])
    if "base_frame" in goal_data:
        goal.base_frame = str(goal_data["base_frame"])
    if "nav_ready_timeout_sec" in goal_data:
        goal.nav_ready_timeout_sec = float(goal_data["nav_ready_timeout_sec"])
    if "require_nav2_lifecycle" in goal_data:
        goal.require_nav2_lifecycle = _bool_value(
            goal_data["require_nav2_lifecycle"],
            f"{label}.require_nav2_lifecycle",
        )

    return goal


def build_amr_goal_from_step(step: dict[str, Any]) -> AmrGoal:
    goal_data = step.get("goal")
    if not isinstance(goal_data, dict):
        raise ValueError(f"{step_label(step)} move step must contain goal")

    goal = build_amr_goal_from_goal_data(goal_data, step_label(step))
    role = str(step.get("role", "")).strip()
    station_id = str(step.get("station_id", "")).strip()
    has_fine_distance = (
        "fine_distance_m" in goal_data
        or "fine_distance" in goal_data
    )
    if (role == "return_home" or station_id in HOME_STATION_IDS) and not has_fine_distance:
        goal.fine_distance = HOME_FINE_DISTANCE_M

    return goal


def build_amr_goal_from_order(order: dict[str, Any]) -> AmrGoal:
    for step in route_steps_from_order(order):
        if step.get("type") == "move":
            return build_amr_goal_from_step(step)

    raise ValueError("order route_plan has no move step")


def is_return_home_order(order: dict[str, Any]) -> bool:
    command = str(order.get("command", "")).strip()
    return command == RETURN_HOME_COMMAND


def is_manual_move_order(order: dict[str, Any]) -> bool:
    command = str(order.get("command", "")).strip()
    return command == MANUAL_MOVE_COMMAND


def should_cancel_previous_orders(order: dict[str, Any]) -> bool:
    task = order.get("task")
    task_cancel = isinstance(task, dict) and bool(task.get("cancel_previous"))
    return bool(order.get("cancel_previous")) or task_cancel or is_return_home_order(order)


def is_home_step(step: dict[str, Any]) -> bool:
    station_id = str(step.get("station_id", "")).strip()
    role = str(step.get("role", "")).strip()
    return station_id in HOME_STATION_IDS or role == "return_home"


def home_recovery_attempt(order: dict[str, Any]) -> int:
    try:
        return int(order.get("home_recovery_attempt", 0))
    except (TypeError, ValueError):
        return 0


def create_internal_return_home_order(
    failed_order: dict[str, Any],
    failed_step: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    station_id = str(failed_step.get("station_id") or "home")
    station_name = str(failed_step.get("station_name") or "초기 위치 / 복귀 위치")
    goal_data = failed_step.get("goal")
    goal = dict(goal_data) if isinstance(goal_data, dict) else {}
    goal.setdefault("fine_distance_m", HOME_FINE_DISTANCE_M)
    attempt = home_recovery_attempt(failed_order) + 1

    try:
        supersedes_order_id = order_id(failed_order)
    except ValueError:
        supersedes_order_id = ""

    route_steps = [
        {
            "type": "move",
            "step_id": f"move_{station_id}_recovery_{attempt}",
            "role": "return_home",
            "station_id": station_id,
            "station_name": station_name,
            "goal": goal,
        }
    ]

    return {
        "order_id": make_command_id("return_home_recovery"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "state": "queued",
        "command": RETURN_HOME_COMMAND,
        "cancel_previous": True,
        "home_recovery_attempt": attempt,
        "supersedes_order_id": supersedes_order_id,
        "recovery_reason": reason,
        "customer": {
            "delivery_station": station_id,
        },
        "items": [],
        "total_quantity": 0,
        "total_price": 0,
        "task": {
            "cancel_previous": True,
            "nav_goal": goal,
            "route_plan": {
                "start_station_id": station_id,
                "return_station_id": station_id,
                "steps": route_steps,
            },
        },
    }


def is_object_approach_step(step: dict[str, Any]) -> bool:
    return str(step.get("role", "")).strip() == "object_approach"


def route_steps_from_order(order: dict[str, Any]) -> list[dict[str, Any]]:
    task = order.get("task")
    if not isinstance(task, dict):
        raise ValueError("order.task must be an object")

    route_plan = task.get("route_plan")
    if isinstance(route_plan, dict):
        steps = route_plan.get("steps")
        if isinstance(steps, list) and steps:
            normalized_steps = []
            for index, step in enumerate(steps):
                if not isinstance(step, dict):
                    raise ValueError(f"route step {index + 1} must be an object")
                normalized_steps.append(dict(step))
            validate_route_steps(normalized_steps)
            return normalized_steps

    nav_goal = task.get("nav_goal")
    if isinstance(nav_goal, dict):
        legacy_step = {
            "type": "move",
            "step_id": "legacy_move",
            "goal": nav_goal,
        }
        validate_route_steps([legacy_step])
        return [legacy_step]

    raise ValueError("order.task.route_plan.steps or order.task.nav_goal is required")


def validate_route_steps(steps: list[dict[str, Any]]) -> None:
    for index, step in enumerate(steps):
        step_type = str(step.get("type", "")).strip()

        if step_type == "move":
            build_amr_goal_from_step(step)
            continue

        if step_type == "pick":
            product_id = str(step.get("product_id", "")).strip()
            object_id = str(step.get("object_id", "")).strip()
            if not product_id and not object_id:
                raise ValueError(
                    f"pick step {index + 1} is missing product_id or object_id"
                )
            continue

        raise ValueError(f"unsupported route step type at {index + 1}: {step_type}")


def order_id(order: dict[str, Any]) -> str:
    value = str(order.get("order_id", "")).strip()
    if not value:
        raise ValueError("order_id is required")
    return value


def order_product_name(order: dict[str, Any]) -> str:
    if is_return_home_order(order):
        return "초기 위치 복귀"

    if is_manual_move_order(order):
        return "직접 입력 위치"

    items = order.get("items")
    if isinstance(items, list) and items:
        first_item = items[0]
        if isinstance(first_item, dict):
            first_name = str(
                first_item.get("product_name")
                or first_item.get("product_id")
                or "product"
            )
            if len(items) > 1:
                return f"{first_name} 외 {len(items) - 1}개"
            return first_name
    return "product"


def order_quantity(order: dict[str, Any]) -> int:
    quantity = order.get("total_quantity")
    if quantity is not None:
        return int(quantity)

    items = order.get("items")
    if isinstance(items, list):
        total = 0
        for item in items:
            if isinstance(item, dict):
                total += int(item.get("quantity", 0))
        if total > 0:
            return total

    return 1


def step_label(step: dict[str, Any]) -> str:
    if is_object_approach_step(step):
        return str(
            step.get("product_name")
            or step.get("object_id")
            or step.get("station_name")
            or step.get("station_id")
        )

    if step.get("station_id"):
        return str(step.get("station_name") or step.get("station_id"))

    return str(
        step.get("product_name")
        or step.get("product_id")
        or step.get("step_id")
        or "route step"
    )


def status_step_summary(
    step: dict[str, Any],
    index: int,
    total: int,
) -> dict[str, Any]:
    return {
        "index": index + 1,
        "total": total,
        "type": step.get("type"),
        "step_id": step.get("step_id"),
        "product_id": step.get("product_id"),
        "object_id": step.get("object_id"),
        "station_id": step.get("station_id"),
        "vision_text": step.get("vision_text"),
        "label": step_label(step),
    }


def goal_to_status(goal: AmrGoal) -> dict[str, Any]:
    align_yaw_deg = (
        goal.goal_yaw_deg
        if goal.align_yaw_deg is None
        else goal.align_yaw_deg
    )
    return {
        "x": goal.goal_x,
        "y": goal.goal_y,
        "yaw_deg": goal.goal_yaw_deg,
        "align_yaw_deg": align_yaw_deg,
        "fine_distance_m": goal.fine_distance,
        "goal_frame": goal.goal_frame,
        "align_frame": goal.align_frame,
        "base_frame": goal.base_frame,
        "require_nav2_lifecycle": goal.require_nav2_lifecycle,
    }


class UiOrderNavigator(AmrNavigator):
    """AMR navigator that consumes Streamlit route-plan order payloads."""

    def __init__(
        self,
        order_topic: str,
        order_file: Path,
        status_file: Path,
        vision_request_file: Path,
        m0609_command_file: Path,
        m0609_status_file: Path,
        vision_compare_before_approach: bool,
        vision_compare_required: bool,
        vision_compare_classes: list[str],
        vision_camera_pose_source: str,
        vision_camera_prim_path: str | None,
        vision_camera_query: str,
        vision_compare_timeout_sec: float,
        vision_compare_warmup_sec: float,
        vision_compare_lookup_timeout_sec: float,
        vision_debug_report: bool,
        save_vision_result: bool,
        vision_result_output_dir: Path,
        vision_result_overlay_mode: str,
        poll_order_file: bool,
        pick_delay_sec: float,
        m0609_poll_sec: float,
        vision_request_topic: str,
    ) -> None:
        super().__init__(node_name="main_ui_test")

        self.order_file = order_file
        self.status_file = status_file
        self.vision_request_file = vision_request_file
        self.m0609_command_file = m0609_command_file
        self.m0609_status_file = m0609_status_file
        self.vision_compare_before_approach = bool(vision_compare_before_approach)
        self.vision_compare_required = bool(vision_compare_required)
        self.vision_compare_classes = list(vision_compare_classes or ["box"])
        self.vision_camera_pose_source = vision_camera_pose_source
        self.vision_camera_prim_path = vision_camera_prim_path
        self.vision_camera_query = vision_camera_query
        self.vision_compare_timeout_sec = max(0.1, float(vision_compare_timeout_sec))
        self.vision_compare_warmup_sec = max(0.0, float(vision_compare_warmup_sec))
        self.vision_compare_lookup_timeout_sec = max(
            0.01,
            float(vision_compare_lookup_timeout_sec),
        )
        self.vision_debug_report = bool(vision_debug_report)
        self.save_vision_result = bool(save_vision_result)
        self.vision_result_output_dir = Path(vision_result_output_dir).expanduser()
        self.vision_result_overlay_mode = str(vision_result_overlay_mode or "highest-confidence")
        self.poll_order_file_enabled = poll_order_file
        self.pick_delay_sec = max(0.1, float(pick_delay_sec))
        self.m0609_poll_sec = max(0.05, float(m0609_poll_sec))
        self.pending_orders: deque[dict[str, Any]] = deque()
        self.seen_order_ids: set[str] = set()
        self.active_order: dict[str, Any] | None = None
        self.active_order_id: str | None = None
        self.active_steps: list[dict[str, Any]] = []
        self.active_step: dict[str, Any] | None = None
        self.active_step_index = 0
        self.active_pick_sequence: list[dict[str, Any]] = []
        self.active_pick_command: dict[str, Any] | None = None
        self.active_pick_command_index = 0
        self.pending_home_recovery_order: dict[str, Any] | None = None
        self.last_polled_modified_ns: int | None = None
        self.last_ui_state: str | None = None
        self.completed_orders = 0
        self.pick_timer = None
        self.backup_timer = None
        self.backup_started_at: float | None = None
        self.backup_duration_sec = 0.0
        self.cmd_vel_pub = self.create_publisher(
            Twist,
            PRE_HOME_BACKUP_CMD_VEL_TOPIC,
            10,
        )

        self.order_sub = self.create_subscription(
            String,
            order_topic,
            self._order_topic_callback,
            10,
        )
        self.vision_request_pub = self.create_publisher(
            String,
            vision_request_topic,
            10,
        )
        self.status_timer = self.create_timer(0.5, self._mirror_navigation_status)

        self.get_logger().info(f"listening for UI orders on {order_topic}")
        if self.poll_order_file_enabled:
            self.get_logger().info(f"watching UI order file: {self.order_file}")
        self.get_logger().info(f"writing UI status file: {self.status_file}")
        self.get_logger().info(
            f"writing vision request file: {self.vision_request_file}"
        )
        self.get_logger().info(f"writing M0609 command file: {self.m0609_command_file}")
        self.get_logger().info(f"reading M0609 status file: {self.m0609_status_file}")
        self.get_logger().info(
            "vision xy compare before approach: "
            f"{self.vision_compare_before_approach}, "
            f"classes={self.vision_compare_classes}, "
            f"camera_pose_source={self.vision_camera_pose_source}, "
            f"debug_report={self.vision_debug_report}, "
            f"save_result={self.save_vision_result}, "
            f"output_dir={self.vision_result_output_dir}, "
            f"overlay_mode={self.vision_result_overlay_mode}"
        )
        self.get_logger().info(
            f"publishing vision requests on {vision_request_topic}"
        )

    def ignore_current_order_file(self) -> None:
        try:
            self.last_polled_modified_ns = self.order_file.stat().st_mtime_ns
        except OSError:
            self.last_polled_modified_ns = None

    def poll_order_file(self) -> None:
        if not self.poll_order_file_enabled:
            return

        try:
            modified_ns = self.order_file.stat().st_mtime_ns
        except OSError:
            return

        if self.last_polled_modified_ns == modified_ns:
            return

        self.last_polled_modified_ns = modified_ns
        order = read_json_file(self.order_file)
        if order is None:
            self.get_logger().warning(f"failed to read order file: {self.order_file}")
            return

        self.queue_order(order, source=str(self.order_file))

    def _order_topic_callback(self, msg: String) -> None:
        try:
            order = json.loads(msg.data)
        except json.JSONDecodeError as error:
            self.get_logger().warning(f"failed to parse UI order JSON: {error}")
            return

        if not isinstance(order, dict):
            self.get_logger().warning("UI order topic payload must be a JSON object")
            return

        self.queue_order(order, source="topic")

    def queue_order(self, order: dict[str, Any], source: str) -> None:
        try:
            current_order_id = order_id(order)
            route_steps_from_order(order)
        except (TypeError, ValueError) as error:
            self.get_logger().error(f"invalid UI order from {source}: {error}")
            self._write_order_status(
                order,
                state="error",
                message=f"Invalid order payload: {error}",
            )
            return

        if current_order_id in self.seen_order_ids:
            return

        if should_cancel_previous_orders(order):
            self._forget_existing_orders(current_order_id)

        self.seen_order_ids.add(current_order_id)
        self.pending_orders.append(order)
        message = (
            "기존 이동 명령을 정리하고 초기 위치 복귀 명령을 접수했습니다."
            if is_return_home_order(order)
            else f"주문을 접수했습니다: {order_product_name(order)}"
        )
        self._write_order_status(
            order,
            state="accepted",
            message=message,
        )
        self.get_logger().info(
            f"queued UI order from {source}: order_id={current_order_id}, "
            f"items={order_product_name(order)}"
        )

    def _forget_existing_orders(self, next_order_id: str) -> None:
        pending_count = len(self.pending_orders)
        had_active_order = self.active_order is not None
        self.pending_orders.clear()
        self.cancel_current_goal()
        self._reset_active_order()
        self.get_logger().warning(
            "cleared UI movement commands before starting "
            f"{next_order_id}: pending={pending_count}, active={had_active_order}"
        )

    def start_next_order_if_idle(self) -> None:
        if self.active_order is not None or not self.pending_orders:
            return

        order = self.pending_orders.popleft()
        self.active_order = order
        self.active_order_id = order_id(order)
        self.active_steps = route_steps_from_order(order)
        self.active_step_index = 0
        self.active_step = None
        self.last_ui_state = None

        self.get_logger().info(
            f"starting UI route plan: order_id={self.active_order_id}, "
            f"steps={len(self.active_steps)}"
        )
        self._start_next_route_step()

    def _start_next_route_step(self) -> None:
        if self.active_order is None:
            return

        if self.active_step_index >= len(self.active_steps):
            self._finish_active_order()
            return

        step = self.active_steps[self.active_step_index]
        step_type = str(step.get("type", "")).strip()
        self.active_step = step
        self.last_ui_state = None

        if step_type == "move":
            self._start_move_step(step)
            return

        if step_type == "pick":
            self._start_pick_step(step)
            return

        self._fail_active_order(f"Unsupported route step type: {step_type}")

    def _start_move_step(self, step: dict[str, Any]) -> None:
        if self.active_order is None:
            return

        try:
            goal = build_amr_goal_from_step(step)
        except ValueError as error:
            self._fail_active_order(str(error))
            return

        if is_home_step(step):
            status_state = "returning_home"
            message = (
                f"{step_label(step)}로 복귀합니다. "
                f"x={goal.goal_x:.3f}, y={goal.goal_y:.3f}, "
                f"yaw={goal.goal_yaw_deg:.1f}"
            )
        elif is_object_approach_step(step):
            status_state = "navigating"
            message = (
                f"{step_label(step)} 접근 위치로 이동합니다. "
                f"x={goal.goal_x:.3f}, y={goal.goal_y:.3f}, "
                f"yaw={goal.goal_yaw_deg:.1f}"
            )
        else:
            status_state = "delivering" if step.get("station_id") else "navigating"
            message = (
                f"{step_label(step)}로 이동합니다. "
                f"x={goal.goal_x:.3f}, y={goal.goal_y:.3f}, "
                f"yaw={goal.goal_yaw_deg:.1f}"
            )

        self._write_order_status(
            self.active_order,
            state=status_state,
            message=message,
            product_name=step_label(step),
            nav_goal=goal_to_status(goal),
            nav_state=self.state,
            route_step=status_step_summary(
                step,
                self.active_step_index,
                len(self.active_steps),
            ),
        )
        self.get_logger().info(message)
        self.start(goal, on_done=self._on_move_done)

    def _next_pick_step_for_active_route(self) -> dict[str, Any] | None:
        for index in range(self.active_step_index + 1, len(self.active_steps)):
            step = self.active_steps[index]
            if str(step.get("type", "")).strip() == "pick":
                return step
        return None

    def before_fine_approach(self) -> bool:
        if (
            not self.vision_compare_before_approach
            or self.active_order is None
            or self.active_step is None
            or not is_object_approach_step(self.active_step)
        ):
            return True

        try:
            self._run_vision_xy_compare_before_fine_approach()
        except Exception as error:
            message = f"vision xy compare before fine approach failed: {error}"
            if self.vision_compare_required:
                self._fail_active_order(message)
                return False
            self.get_logger().warning(message)
        return True

    def _run_vision_xy_compare_before_fine_approach(self) -> None:
        pick_step = self._next_pick_step_for_active_route()
        if pick_step is None:
            raise RuntimeError("no upcoming pick step found for vision comparison")

        actual = pick_position_from_step(pick_step)

        from vision.box_coordinate_estimator import estimate_box_world_from_current_camera

        self.get_logger().info(
            "running vision xy compare before fine approach: "
            f"classes={self.vision_compare_classes}, "
            f"camera_pose_source={self.vision_camera_pose_source}"
        )
        live = estimate_box_world_from_current_camera(
            timeout_sec=self.vision_compare_timeout_sec,
            warmup_sec=self.vision_compare_warmup_sec,
            lookup_timeout_sec=self.vision_compare_lookup_timeout_sec,
            camera_pose_source=self.vision_camera_pose_source,
            camera_prim_path=self.vision_camera_prim_path,
            camera_query=self.vision_camera_query,
            classes=self.vision_compare_classes,
            min_select_conf=0.10,
            select_mode="image-center",
            estimate_mode="surface-slice",
            reference_world_xyz_m=actual,
        )
        if self.save_vision_result:
            try:
                self._save_vision_compare_result(live, actual, pick_step)
            except Exception as error:
                self.get_logger().warning(
                    f"failed to save vision result under vlm_test: {error}"
                )

        if self.vision_debug_report:
            from vision.box_debug_report import print_box_debug_report

            print_box_debug_report(live)

        predicted = live.result.predicted_object_world_xyz_m
        actual_x = float(actual[0])
        actual_y = float(actual[1])
        predicted_x = float(predicted[0])
        predicted_y = float(predicted[1])
        delta_x = predicted_x - actual_x
        delta_y = predicted_y - actual_y
        error_xy = math.hypot(delta_x, delta_y)
        line = (
            "[VISION XY COMPARE] "
            f"actual_xy=({actual_x:.6f}, {actual_y:.6f}) "
            f"vision_xy=({predicted_x:.6f}, {predicted_y:.6f}) "
            f"delta_xy=({delta_x:.6f}, {delta_y:.6f}) "
            f"error_xy_m={error_xy:.6f}"
        )
        print(line, flush=True)
        self.get_logger().info(
            f"{line} camera_pose_source={live.camera_pose_world_source}"
        )

    def _save_vision_compare_result(
        self,
        live,
        actual_world_xyz_m: list[float],
        pick_step: dict[str, Any],
    ) -> None:
        from vision.box_coordinate_estimator import (
            detection_to_dict,
            live_box_coordinate_result_to_dict,
            save_debug_overlay,
            write_result_json,
        )
        from vision.box_debug_report import box_debug_report_to_dict

        output_dir = self.vision_result_output_dir
        if not output_dir.is_absolute():
            output_dir = Path.cwd() / output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        order_part = safe_filename_part(self.active_order_id or "order")
        label_part = safe_filename_part(step_label(pick_step), "pick")
        stem = f"main_ui_vision_{timestamp}_{order_part}_{label_part}"
        overlay_path = output_dir / f"{stem}_overlay.png"
        json_path = output_dir / f"{stem}_result.json"

        saved_overlay = save_debug_overlay(
            live.image_rgb,
            live.result.detections,
            live.result,
            overlay_path,
            overlay_mode=self.vision_result_overlay_mode,
        )
        overlay_detection = (
            max(live.result.detections, key=lambda item: float(item.confidence))
            if live.result.detections
            else None
        )
        payload = live_box_coordinate_result_to_dict(live)
        payload.update(
            {
                "runner": "main_ui_test",
                "order_id": self.active_order_id,
                "active_move_step": (
                    status_step_summary(
                        self.active_step,
                        self.active_step_index,
                        len(self.active_steps),
                    )
                    if self.active_step is not None
                    else None
                ),
                "upcoming_pick_step": status_step_summary(
                    pick_step,
                    self.active_step_index + 1,
                    len(self.active_steps),
                ),
                "actual_world_xyz_m": [float(value) for value in actual_world_xyz_m],
                "actual_xy_m": [
                    float(actual_world_xyz_m[0]),
                    float(actual_world_xyz_m[1]),
                ],
                "overlay_path": str(saved_overlay),
                "overlay_detection_mode": self.vision_result_overlay_mode,
                "overlay_detection": (
                    detection_to_dict(overlay_detection)
                    if overlay_detection is not None
                    else None
                ),
                "debug_report": box_debug_report_to_dict(live),
            }
        )
        saved_json = write_result_json(payload, json_path)
        print(
            f"[VISION RESULT SAVED] json={saved_json} overlay={saved_overlay}",
            flush=True,
        )
        self.get_logger().info(
            f"saved vision result json={saved_json} overlay={saved_overlay}"
        )

    def _start_pick_step(self, step: dict[str, Any]) -> None:
        if self.active_order is None:
            return

        self.state = "PICKING"
        self._cancel_pick_timer()
        vision_request = self._publish_vision_request(step)
        try:
            self.active_pick_sequence = self._build_pick_sequence(step)
        except ValueError as error:
            self._fail_active_order(str(error))
            return

        self.active_pick_command = None
        self.active_pick_command_index = 0
        self._write_order_status(
            self.active_order,
            state="picking",
            message=f"{step_label(step)} M0609 피킹 시퀀스를 시작합니다.",
            product_name=step_label(step),
            vision_text=step.get("vision_text"),
            pick_target=step.get("pick_target"),
            vision_request=vision_request,
            m0609_sequence=[
                {
                    "index": index + 1,
                    "label": command["label"],
                    "mode": command["payload"].get("mode"),
                }
                for index, command in enumerate(self.active_pick_sequence)
            ],
            route_step=status_step_summary(
                step,
                self.active_step_index,
                len(self.active_steps),
            ),
        )
        self.get_logger().info(f"starting M0609 pick sequence: {step_label(step)}")
        self._start_next_pick_command()

    def _build_pick_sequence(self, step: dict[str, Any]) -> list[dict[str, Any]]:
        pick_position = pick_position_from_step(step)
        placing_position = tray_drop_position_from_step(step)
        pre_place_position = pre_place_position_from_step(step, placing_position)
        pick_frame = pick_frame_from_step(step)
        object_width_m, close_width_m = pick_close_width_m_from_step(step)
        route_step = status_step_summary(
            step,
            self.active_step_index,
            len(self.active_steps),
        )
        metadata = {
            "source": "main_ui_test",
            "order_id": self.active_order_id,
            "step_id": step.get("step_id"),
            "product_id": step.get("product_id"),
            "object_id": step.get("object_id"),
            "object_name": step_label(step),
            "route_step": route_step,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        pre_place_payload = (
            {"pre_place_position": pre_place_position}
            if pre_place_position is not None
            else {}
        )

        # 교안 방식:
        # M0609 제어 파일의 PickPlaceController가 한 번의 coord_only 명령 안에서
        # 접근, 하강, 그립, 리프트, 경유, place, release까지 연속 수행하게 한다.
        # 안정적으로 pick/place가 되던 단일 명령 경로로 유지한다.
        sequence = [
            {
                "label": "PickPlaceController 연속 pick -> tray drop",
                "success_states": {"done"},
                "timeout_sec": DEFAULT_PICK_PLACE_TIMEOUT_SEC,
                "payload": {
                    **metadata,
                    "id": make_command_id("ui_pick_place_controller"),
                    "mode": "coord_only",
                    "frame": pick_frame,
                    "start": pick_position,
                    "end": placing_position,
                    "pick_position": pick_position,
                    "placing_position": placing_position,
                    **pre_place_payload,
                    "gripper_width_m": close_width_m,
                    "gripper_close_joint": PICK_PLACE_GRIPPER_CLOSE_JOINT,
                    "object_width_m": object_width_m,
                    "gripper_contact_margin_m": PICK_GRIPPER_CONTACT_MARGIN_M,
                },
            },
            {
                "label": "pick 이전 자세로 return",
                "success_states": {"joint_done"},
                "timeout_sec": DEFAULT_JOINT_COMMAND_TIMEOUT_SEC,
                "payload": {
                    **metadata,
                    "id": make_command_id("ui_joint_return"),
                    "mode": "joint_control",
                    "unit": "deg",
                    "arm_joints_deg": PICK_RETURN_JOINTS_DEG,
                    "joint_steps": 60,
                },
            },
        ]
        return sequence

    def _start_next_pick_command(self) -> None:
        self._cancel_pick_timer()
        if self.active_order is None or self.active_step is None:
            return

        if self.active_pick_command_index >= len(self.active_pick_sequence):
            self._finish_pick_step()
            return

        command = self.active_pick_sequence[self.active_pick_command_index]
        payload = command["payload"]
        try:
            atomic_write_json(self.m0609_command_file, payload)
        except OSError as error:
            self._fail_active_order(f"M0609 command write failed: {error}")
            return

        command["started_at"] = time.monotonic()
        command["started_wall_time"] = time.time()
        self.active_pick_command = command
        self._write_order_status(
            self.active_order,
            state="picking",
            message=(
                f"M0609 명령 {self.active_pick_command_index + 1}/"
                f"{len(self.active_pick_sequence)} 실행 중: {command['label']}"
            ),
            product_name=step_label(self.active_step),
            m0609_command={
                "id": payload.get("id"),
                "mode": payload.get("mode"),
                "label": command["label"],
                "command_file": str(self.m0609_command_file),
            },
            route_step=status_step_summary(
                self.active_step,
                self.active_step_index,
                len(self.active_steps),
            ),
        )
        self.get_logger().info(
            f"sent M0609 command {payload.get('id')}: {command['label']}"
        )
        self.pick_timer = self.create_timer(
            self.m0609_poll_sec,
            self._poll_pick_command,
        )

    def _poll_pick_command(self) -> None:
        if (
            self.active_order is None
            or self.active_step is None
            or self.active_pick_command is None
        ):
            return

        command = self.active_pick_command
        payload = command["payload"]
        command_id = str(payload.get("id", ""))
        status = read_json_file(self.m0609_status_file)
        state = str(status.get("state", "") if isinstance(status, dict) else "")
        status_id = str(status.get("id", "") if isinstance(status, dict) else "")
        elapsed = time.monotonic() - float(command["started_at"])
        started_wall_time = float(command.get("started_wall_time", 0.0))
        try:
            status_time = float(status.get("time", 0.0) if isinstance(status, dict) else 0.0)
        except (TypeError, ValueError):
            status_time = 0.0

        if status_id == command_id and is_m0609_error_state(state):
            message = str(status.get("message") or status.get("error") or state)
            self._fail_active_order(f"M0609 command failed: {message}")
            return

        if status_id == command_id and is_m0609_success_state(
            state,
            command["success_states"],
        ):
            self.get_logger().info(
                f"M0609 command done {command_id}: {command['label']}"
            )
            self.active_pick_command_index += 1
            self.active_pick_command = None
            self._start_next_pick_command()
            return

        if (
            state == "waiting_command"
            and status_time >= started_wall_time
            and elapsed >= DEFAULT_WAITING_COMMAND_DONE_GRACE_SEC
        ):
            self.get_logger().warning(
                "M0609 command returned to waiting_command without visible "
                f"success state; treating as done: {command_id} / {command['label']}"
            )
            self.active_pick_command_index += 1
            self.active_pick_command = None
            self._start_next_pick_command()
            return

        if elapsed > float(command["timeout_sec"]):
            self._fail_active_order(
                f"M0609 command timeout after {elapsed:.1f}s: {command['label']}"
            )
            return

    def _publish_vision_request(self, step: dict[str, Any]) -> dict[str, Any] | None:
        vision_text = str(step.get("vision_text", "")).strip()
        if not vision_text:
            return None

        payload = {
            "order_id": self.active_order_id,
            "step_id": step.get("step_id"),
            "product_id": step.get("product_id"),
            "object_id": step.get("object_id"),
            "object_name": step_label(step),
            "vision_text": vision_text,
            "classes": [vision_text],
            "pick_target": step.get("pick_target"),
            "route_step": status_step_summary(
                step,
                self.active_step_index,
                len(self.active_steps),
            ),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        try:
            atomic_write_json(self.vision_request_file, payload)
        except OSError as error:
            self.get_logger().error(f"failed to write vision request file: {error}")

        message = String()
        message.data = json.dumps(payload, ensure_ascii=False)
        self.vision_request_pub.publish(message)
        self.get_logger().info(
            f"published vision request for {step_label(step)}: {vision_text}"
        )
        return payload

    def _finish_pick_step(self) -> None:
        self._cancel_pick_timer()
        self.active_pick_sequence = []
        self.active_pick_command = None
        self.active_pick_command_index = 0
        self.active_step_index += 1

        if self._should_backup_before_home():
            self._start_pre_home_backup()
            return

        self._start_next_route_step()

    def _should_backup_before_home(self) -> bool:
        """Return True when the next route step is the return-home move."""
        if self.active_order is None:
            return False

        if self.active_step_index >= len(self.active_steps):
            return False

        next_step = self.active_steps[self.active_step_index]
        return is_home_step(next_step)

    def _publish_backup_twist(self, linear_x: float) -> None:
        twist = Twist()
        twist.linear.x = float(linear_x)
        twist.angular.z = 0.0
        self.cmd_vel_pub.publish(twist)

    def _stop_backup_motion(self) -> None:
        self._publish_backup_twist(0.0)

    def _start_pre_home_backup(self) -> None:
        """Move backward a short distance before rotating/navigating home."""
        if self.active_order is None:
            return

        self._cancel_backup_timer(stop=False)

        distance_m = max(0.0, float(PRE_HOME_BACKUP_DISTANCE_M))
        speed_mps = max(0.01, abs(float(PRE_HOME_BACKUP_SPEED_MPS)))
        self.backup_duration_sec = distance_m / speed_mps
        self.backup_started_at = time.monotonic()
        self.state = "BACKING_AWAY_BEFORE_HOME"

        next_step = self.active_steps[self.active_step_index]
        self._write_order_status(
            self.active_order,
            state="returning_home",
            message=(
                f"초기 위치 복귀 전 선반과 트레이 간섭을 피하기 위해 "
                f"{distance_m:.2f} m 후진합니다."
            ),
            product_name=order_product_name(self.active_order),
            backup_distance_m=distance_m,
            backup_speed_mps=speed_mps,
            route_step=status_step_summary(
                next_step,
                self.active_step_index,
                len(self.active_steps),
            ),
        )
        self.get_logger().info(
            f"pre-home backup: {distance_m:.2f} m backward at {speed_mps:.2f} m/s"
        )

        # 첫 명령을 즉시 한 번 보내고, 이후 timer로 유지한다.
        self._publish_backup_twist(-speed_mps)
        self.backup_timer = self.create_timer(
            PRE_HOME_BACKUP_PERIOD_SEC,
            self._pre_home_backup_timer_callback,
        )

    def _pre_home_backup_timer_callback(self) -> None:
        if self.active_order is None:
            self._cancel_backup_timer(stop=True)
            return

        if self.backup_started_at is None:
            self._cancel_backup_timer(stop=True)
            self._start_next_route_step()
            return

        elapsed = time.monotonic() - self.backup_started_at
        if elapsed < self.backup_duration_sec:
            self._publish_backup_twist(-abs(float(PRE_HOME_BACKUP_SPEED_MPS)))
            return

        self._cancel_backup_timer(stop=True)
        self.get_logger().info(
            f"pre-home backup done: {PRE_HOME_BACKUP_DISTANCE_M:.2f} m"
        )
        self._start_pre_home_right_turn()

    def _start_pre_home_right_turn(self) -> None:
        """Rotate right before sending the return-home Nav2 goal."""
        if self.active_order is None:
            return

        if self.active_step_index >= len(self.active_steps):
            self._start_next_route_step()
            return

        next_step = self.active_steps[self.active_step_index]
        self.state = "TURNING_RIGHT_BEFORE_HOME"

        self._write_order_status(
            self.active_order,
            state="returning_home",
            message=(
                f"후진 완료. 초기 위치 복귀 전 AMR 기준 오른쪽으로 "
                f"{abs(PRE_HOME_RIGHT_TURN_DEG):.0f}도 회전합니다."
            ),
            product_name=order_product_name(self.active_order),
            pre_home_right_turn_deg=PRE_HOME_RIGHT_TURN_DEG,
            route_step=status_step_summary(
                next_step,
                self.active_step_index,
                len(self.active_steps),
            ),
        )
        self.get_logger().info(
            f"pre-home right turn: {PRE_HOME_RIGHT_TURN_DEG:.1f} deg"
        )

        self.start_yaw_turn(
            PRE_HOME_RIGHT_TURN_DEG,
            on_done=self._on_pre_home_right_turn_done,
        )

    def _on_pre_home_right_turn_done(self, result: AmrNavigationResult) -> None:
        if self.active_order is None:
            return

        if not result.success:
            self._fail_active_order(
                f"pre-home right turn failed: {result.message}"
            )
            return

        self._write_order_status(
            self.active_order,
            state="returning_home",
            message="오른쪽 90도 회전 완료. 초기 위치로 복귀합니다.",
            product_name=order_product_name(self.active_order),
        )
        self.get_logger().info("pre-home right turn done; starting return-home route.")
        self._start_next_route_step()

    def _cancel_backup_timer(self, *, stop: bool = True) -> None:
        if self.backup_timer is not None:
            self.backup_timer.cancel()
            self.backup_timer = None

        self.backup_started_at = None
        self.backup_duration_sec = 0.0

        if stop and hasattr(self, "cmd_vel_pub"):
            self._stop_backup_motion()

    def _on_move_done(self, result: AmrNavigationResult) -> None:
        if self.active_order is None:
            return

        if not result.success:
            if self._can_attempt_home_recovery():
                self._start_home_recovery(result.message)
                return
            self._fail_active_order(result.message)
            return

        self.active_step_index += 1
        self._start_next_route_step()

    def _can_attempt_home_recovery(self) -> bool:
        if self.active_order is None or self.active_step is None:
            return False
        if not is_home_step(self.active_step):
            return False
        return home_recovery_attempt(self.active_order) < MAX_HOME_RECOVERY_ATTEMPTS

    def _start_home_recovery(self, reason: str) -> None:
        if self.active_order is None or self.active_step is None:
            return

        recovery_order = create_internal_return_home_order(
            self.active_order,
            self.active_step,
            reason,
        )
        self.pending_home_recovery_order = recovery_order
        self._write_order_status(
            self.active_order,
            state="returning_home",
            message=(
                "초기 위치 복귀가 실패하여 180도 회전 후 "
                "UI 초기 위치 복귀 신호로 재시도합니다."
            ),
            product_name=order_product_name(self.active_order),
            recovery_reason=reason,
            recovery_turn_deg=HOME_RECOVERY_TURN_DEG,
            recovery_order_id=recovery_order.get("order_id"),
        )
        self.get_logger().warning(
            "home navigation failed; starting recovery turn before "
            f"return_home retry: {reason}"
        )
        self.start_yaw_turn(
            HOME_RECOVERY_TURN_DEG,
            on_done=self._on_home_recovery_turn_done,
        )

    def _on_home_recovery_turn_done(self, result: AmrNavigationResult) -> None:
        if self.active_order is None:
            return

        if not result.success:
            self._fail_active_order(
                f"home recovery turn failed: {result.message}"
            )
            return

        recovery_order = self.pending_home_recovery_order
        if recovery_order is None:
            self._fail_active_order("home recovery order was not prepared")
            return

        previous_order = self.active_order
        recovery_order_id = order_id(recovery_order)
        self._write_order_status(
            previous_order,
            state="returning_home",
            message="180도 회전 완료. UI 초기 위치 복귀 신호로 재시도합니다.",
            product_name=order_product_name(previous_order),
            recovery_order_id=recovery_order_id,
        )
        self.get_logger().warning(
            f"queueing internal return_home recovery order: {recovery_order_id}"
        )
        self._reset_active_order()
        self.seen_order_ids.add(recovery_order_id)
        self.pending_orders.appendleft(recovery_order)
        self.start_next_order_if_idle()

    def _mirror_navigation_status(self) -> None:
        if (
            self.active_order is None
            or self.active_step is None
            or self.active_step.get("type") != "move"
        ):
            return

        base_ui_state, message = NAV_STATE_TO_UI_STATE.get(
            self.state,
            ("running", f"AMR navigation state: {self.state}"),
        )
        if is_home_step(self.active_step):
            ui_state = "returning_home"
            message = "AMR이 초기 위치로 복귀 중입니다."
        elif is_object_approach_step(self.active_step):
            ui_state = base_ui_state
        else:
            ui_state = (
                "delivering"
                if self.active_step.get("station_id") and base_ui_state == "navigating"
                else base_ui_state
            )
        state_key = f"{self.active_step_index}:{ui_state}:{self.state}"

        if state_key == self.last_ui_state:
            return

        self.last_ui_state = state_key
        self._write_order_status(
            self.active_order,
            state=ui_state,
            message=message,
            product_name=step_label(self.active_step),
            nav_state=self.state,
            route_step=status_step_summary(
                self.active_step,
                self.active_step_index,
                len(self.active_steps),
            ),
        )

    def _finish_active_order(self) -> None:
        if self.active_order is None:
            return

        message = (
            "초기 위치 복귀가 완료되었습니다."
            if is_return_home_order(self.active_order)
            else (
                "직접 입력 위치 이동이 완료되었습니다."
                if is_manual_move_order(self.active_order)
                else "모든 상품 경로와 집하장소 이동이 완료되었습니다."
            )
        )
        self._write_order_status(
            self.active_order,
            state="done",
            message=message,
            product_name=order_product_name(self.active_order),
        )
        self.completed_orders += 1
        self._reset_active_order()

    def _fail_active_order(self, message: str) -> None:
        if self.active_order is not None:
            self._write_order_status(
                self.active_order,
                state="error",
                message=message,
                product_name=order_product_name(self.active_order),
            )
        self.get_logger().error(message)
        self.completed_orders += 1
        self._reset_active_order()

    def _reset_active_order(self) -> None:
        self._cancel_pick_timer()
        self._cancel_backup_timer(stop=True)
        self.active_order = None
        self.active_order_id = None
        self.active_steps = []
        self.active_step = None
        self.active_step_index = 0
        self.active_pick_sequence = []
        self.active_pick_command = None
        self.active_pick_command_index = 0
        self.pending_home_recovery_order = None
        self.last_ui_state = None

    def _write_order_status(
        self,
        order: dict[str, Any],
        state: str,
        message: str,
        **extra: Any,
    ) -> None:
        try:
            current_order_id = order_id(order)
        except ValueError:
            current_order_id = ""

        product_name = str(extra.pop("product_name", order_product_name(order)))
        status: dict[str, Any] = {
            "order_id": current_order_id,
            "state": state,
            "product_name": product_name,
            "quantity": order_quantity(order),
            "message": message,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        if order.get("command"):
            status["command"] = str(order.get("command"))
        status.update({key: value for key, value in extra.items() if value is not None})

        try:
            atomic_write_json(self.status_file, status)
        except OSError as error:
            self.get_logger().error(f"failed to write UI status file: {error}")

    def _cancel_pick_timer(self) -> None:
        if self.pick_timer is not None:
            self.pick_timer.cancel()
            self.pick_timer = None

    def cleanup(self) -> None:
        self._cancel_pick_timer()
        self._cancel_backup_timer(stop=True)
        super().cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--order-topic",
        default=os.environ.get("MOBILE_ORDER_TOPIC", DEFAULT_ORDER_TOPIC),
    )
    parser.add_argument(
        "--order-file",
        type=Path,
        default=Path(os.environ.get("MOBILE_ORDER_FILE", str(DEFAULT_ORDER_FILE))),
    )
    parser.add_argument(
        "--status-file",
        type=Path,
        default=Path(os.environ.get("MOBILE_ORDER_STATUS_FILE", str(DEFAULT_STATUS_FILE))),
    )
    parser.add_argument(
        "--vision-request-file",
        type=Path,
        default=Path(
            os.environ.get(
                "MOBILE_ORDER_VISION_REQUEST_FILE",
                str(DEFAULT_VISION_REQUEST_FILE),
            )
        ),
    )
    parser.add_argument(
        "--m0609-command-file",
        type=Path,
        default=Path(os.environ.get("PICK_LOAD_COMMAND_FILE", str(DEFAULT_M0609_COMMAND_FILE))),
    )
    parser.add_argument(
        "--m0609-status-file",
        type=Path,
        default=Path(os.environ.get("PICK_LOAD_STATUS_FILE", str(DEFAULT_M0609_STATUS_FILE))),
    )
    parser.add_argument(
        "--vision-request-topic",
        default=os.environ.get(
            "MOBILE_ORDER_VISION_REQUEST_TOPIC",
            DEFAULT_VISION_REQUEST_TOPIC,
        ),
    )
    parser.add_argument(
        "--no-vision-compare-before-approach",
        action="store_true",
        help="Disable the one-shot vision xy comparison before fine approach.",
    )
    parser.add_argument(
        "--vision-compare-required",
        action="store_true",
        help="Stop the order if the pre-approach vision xy comparison fails.",
    )
    parser.add_argument(
        "--vision-compare-classes",
        nargs="+",
        default=DEFAULT_VISION_COMPARE_CLASSES,
        help="YOLOE class prompts used for the pre-approach xy comparison.",
    )
    parser.add_argument(
        "--vision-camera-pose-source",
        choices=("auto", "tf", "isaac-stage", "pose-json", "manual"),
        default=DEFAULT_VISION_COMPARE_CAMERA_POSE_SOURCE,
        help="Camera pose source for the pre-approach xy comparison.",
    )
    parser.add_argument(
        "--vision-camera-prim-path",
        default=os.environ.get("VISION_CAMERA_PRIM_PATH"),
        help="Camera prim path when --vision-camera-pose-source uses isaac-stage.",
    )
    parser.add_argument(
        "--vision-camera-query",
        default=os.environ.get("VISION_CAMERA_QUERY", "Camera"),
    )
    parser.add_argument(
        "--vision-compare-timeout-sec",
        type=float,
        default=DEFAULT_VISION_COMPARE_TIMEOUT_SEC,
    )
    parser.add_argument(
        "--vision-compare-warmup-sec",
        type=float,
        default=DEFAULT_VISION_COMPARE_WARMUP_SEC,
    )
    parser.add_argument(
        "--vision-compare-lookup-timeout-sec",
        type=float,
        default=DEFAULT_VISION_COMPARE_LOOKUP_TIMEOUT_SEC,
    )
    vision_debug_group = parser.add_mutually_exclusive_group()
    vision_debug_group.add_argument(
        "--vision-debug-report",
        dest="vision_debug_report",
        action="store_true",
        default=DEFAULT_VISION_DEBUG_REPORT,
        help="Print the detailed vision data-log report before fine approach.",
    )
    vision_debug_group.add_argument(
        "--no-vision-debug-report",
        dest="vision_debug_report",
        action="store_false",
        help="Do not print the detailed vision data-log report before fine approach.",
    )
    parser.add_argument(
        "--vision-result-output-dir",
        type=Path,
        default=DEFAULT_VISION_RESULT_OUTPUT_DIR,
        help="Directory where pre-approach vision JSON/overlay results are saved.",
    )
    parser.add_argument(
        "--vision-result-overlay-mode",
        choices=("all", "selected", "highest-confidence"),
        default=DEFAULT_VISION_RESULT_OVERLAY_MODE,
        help=(
            "Which detections are drawn in the saved vision overlay. "
            "highest-confidence saves only the highest-confidence segmentation."
        ),
    )
    vision_save_group = parser.add_mutually_exclusive_group()
    vision_save_group.add_argument(
        "--save-vision-result",
        dest="save_vision_result",
        action="store_true",
        default=DEFAULT_SAVE_VISION_RESULT,
        help="Save pre-approach vision JSON/overlay results under vlm_test.",
    )
    vision_save_group.add_argument(
        "--no-save-vision-result",
        dest="save_vision_result",
        action="store_false",
        help="Do not save pre-approach vision JSON/overlay results under vlm_test.",
    )
    parser.add_argument("--no-file-poll", action="store_true")
    parser.add_argument(
        "--ignore-existing-order",
        action="store_true",
        help="Start watching only after the current order file modification time.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Exit after one order finishes. Useful for live testing.",
    )
    parser.add_argument(
        "--dry-run-order",
        type=Path,
        default=None,
        help="Parse one order JSON and print the resolved AMR route without moving.",
    )
    parser.add_argument("--pick-delay", type=float, default=DEFAULT_PICK_DELAY_SEC)
    parser.add_argument("--m0609-poll-sec", type=float, default=DEFAULT_M0609_POLL_SEC)
    parser.add_argument("--spin-timeout", type=float, default=0.1)
    return parser.parse_args(remove_ros_args()[1:])


def dry_run_order(order_path: Path) -> int:
    order = read_json_file(order_path)
    if order is None:
        print(f"failed to read order JSON: {order_path}")
        return 1

    try:
        steps = route_steps_from_order(order)
    except (TypeError, ValueError) as error:
        print(f"invalid order: {error}")
        return 1

    output_steps: list[dict[str, Any]] = []
    route_plan = order.get("task", {}).get("route_plan", {})
    vision_targets = (
        route_plan.get("vision_targets", [])
        if isinstance(route_plan, dict)
        else []
    )
    for index, step in enumerate(steps):
        step_type = str(step.get("type"))
        row: dict[str, Any] = {
            "index": index + 1,
            "type": step_type,
            "label": step_label(step),
            "product_id": step.get("product_id"),
            "object_id": step.get("object_id"),
            "station_id": step.get("station_id"),
            "role": step.get("role"),
            "vision_text": step.get("vision_text"),
        }

        if step_type == "move":
            row["amr_goal"] = goal_to_status(build_amr_goal_from_step(step))
        elif step_type == "pick":
            row["classes"] = step.get("vision_classes")
            row["pick_target"] = step.get("pick_target")

        output_steps.append(row)

    output = {
        "order_id": order_id(order),
        "product_name": order_product_name(order),
        "quantity": order_quantity(order),
        "vision_targets": vision_targets,
        "steps": output_steps,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def main() -> None:
    args = parse_args()

    if args.dry_run_order is not None:
        raise SystemExit(dry_run_order(args.dry_run_order))

    rclpy.init()
    node = UiOrderNavigator(
        order_topic=args.order_topic,
        order_file=args.order_file,
        status_file=args.status_file,
        vision_request_file=args.vision_request_file,
        m0609_command_file=args.m0609_command_file,
        m0609_status_file=args.m0609_status_file,
        vision_compare_before_approach=not args.no_vision_compare_before_approach,
        vision_compare_required=args.vision_compare_required,
        vision_compare_classes=args.vision_compare_classes,
        vision_camera_pose_source=args.vision_camera_pose_source,
        vision_camera_prim_path=args.vision_camera_prim_path,
        vision_camera_query=args.vision_camera_query,
        vision_compare_timeout_sec=args.vision_compare_timeout_sec,
        vision_compare_warmup_sec=args.vision_compare_warmup_sec,
        vision_compare_lookup_timeout_sec=args.vision_compare_lookup_timeout_sec,
        vision_debug_report=args.vision_debug_report,
        save_vision_result=args.save_vision_result,
        vision_result_output_dir=args.vision_result_output_dir,
        vision_result_overlay_mode=args.vision_result_overlay_mode,
        poll_order_file=not args.no_file_poll,
        pick_delay_sec=args.pick_delay,
        m0609_poll_sec=args.m0609_poll_sec,
        vision_request_topic=args.vision_request_topic,
    )

    if args.ignore_existing_order:
        node.ignore_current_order_file()

    try:
        while rclpy.ok():
            node.poll_order_file()
            node.start_next_order_if_idle()
            rclpy.spin_once(node, timeout_sec=max(0.01, float(args.spin_timeout)))

            if args.once and node.completed_orders >= 1 and node.active_order is None:
                break

    except KeyboardInterrupt:
        node.get_logger().warning("main_ui_test interrupted by user.")

    finally:
        node.cleanup()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
