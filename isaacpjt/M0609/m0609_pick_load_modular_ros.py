from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

try:
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.ros2.bridge")
    simulation_app.update()
    print("[ROS2 BRIDGE] isaacsim.ros2.bridge enabled")
except Exception as exc:
    print(f"[ROS2 BRIDGE WARN] failed to enable isaacsim.ros2.bridge: {exc}")

"""M0609 coordinate-only pick/load for Isaac Sim 5.1.0.

This script does NOT spawn an asset and does NOT search for a prim.
It receives only start/end coordinates through the ROS file bridge.
By default these coordinates are USD stage WORLD coordinates:

  {"mode":"coord_only", "frame":"world", "start":[x,y,z], "end":[x,y,z]}
  {"mode":"pick_close_only", "frame":"world", "pick_position":[x,y,z]}

The robot moves to the world start target, descends according to the existing PickPlaceController
sequence, and either completes pick/drop or stops after closing the gripper at pick position.

Important:
- If there is a physical rigid/collider object at the start pose, the gripper can
  pick it by contact.
- If the object is only visual/no collision/no rigid body, the robot motion will
  run but the object will not be carried. In that case, add physics to the USD
  object or use a prim-path based attachment/physics mode.
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

try:
    from pxr import PhysxSchema
except Exception:
    PhysxSchema = None

from isaacsim.core.api import World
from isaacsim.core.api.materials.physics_material import PhysicsMaterial
from isaacsim.core.prims import SingleGeometryPrim
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator

_THIS_DIR = Path(__file__).resolve().parent
RMPFLOW_DIR = str(_THIS_DIR / "rmpflow")
if RMPFLOW_DIR not in sys.path:
    sys.path.insert(0, RMPFLOW_DIR)

from m0609_pick_place_controller import PickPlaceController
from gripper_width_control import (
    contact_margin_from_env,
    effective_gripper_width_m,
    width_to_close_joint,
)


# -----------------------------------------------------------------------------
# Paths / robot config
# -----------------------------------------------------------------------------
_DEFAULT_SCENE_USD_CANDIDATES = [
    _THIS_DIR / "Collected_m0609_camera/integration_first.usd",
    _THIS_DIR.parent / "Collected_m0609_camera/integration_first.usd",
    _THIS_DIR / "integration_first.usd",
    Path.home() / "Downloads/integration_first.usd",
]

def _resolve_scene_usd_path() -> str:
    env_path = os.environ.get("SCENE_USD", "").strip()
    candidates = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend(_DEFAULT_SCENE_USD_CANDIDATES)

    for candidate in candidates:
        try:
            if candidate.exists():
                return str(candidate)
        except Exception:
            pass

    # Return the explicit path if supplied so the later error message is grounded.
    return env_path or str(_DEFAULT_SCENE_USD_CANDIDATES[0])

USD_PATH = _resolve_scene_usd_path()

ROBOT_CONTAINER_PRIM_PATH = os.environ.get(
    "ROBOT_CONTAINER_PRIM_PATH",
    os.environ.get("ROBOT_PRIM_PATH", "/World/warehouse_prj2/assemble_finish/m0609_camera/m0609"),
)
if ROBOT_CONTAINER_PRIM_PATH.endswith("/base_link"):
    ROBOT_CONTAINER_PRIM_PATH = ROBOT_CONTAINER_PRIM_PATH.rsplit("/", 1)[0]

ARTICULATION_ROOT_PRIM_PATH = os.environ.get(
    "ARTICULATION_ROOT_PRIM_PATH",
    ROBOT_CONTAINER_PRIM_PATH + "/base_link",
)
MANIPULATOR_PRIM_PATH = os.environ.get("MANIPULATOR_PRIM_PATH", ARTICULATION_ROOT_PRIM_PATH)

EE_LINK_NAME = os.environ.get("EE_LINK_NAME", "link_6")
GRIPPER_JOINTS = [
    item.strip()
    for item in os.environ.get("GRIPPER_JOINTS", "finger_joint,right_inner_knuckle_joint").split(",")
    if item.strip()
]
DEFAULT_ARM_JOINT_NAMES = [f"joint_{index}" for index in range(1, 7)]

M0609_URDF_PATH = str(_THIS_DIR / "doosan-robot2/urdf/m0609_isaac_sim.urdf")
M0609_DESCRIPTION_PATH = str(_THIS_DIR / "rmpflow/m0609_description.yaml")
M0609_RMPFLOW_CONFIG_PATH = str(_THIS_DIR / "rmpflow/m0609_rmpflow_common.yaml")

DRIVE_STIFFNESS = float(os.environ.get("DRIVE_STIFFNESS", "1e8"))
DRIVE_DAMPING = float(os.environ.get("DRIVE_DAMPING", "1e4"))
DRIVE_MAX_FORCE = float(os.environ.get("DRIVE_MAX_FORCE", "1e8"))

GRIPPER_OPEN_JOINT_AT_10CM = float(os.environ.get("GRIPPER_OPEN_JOINT_AT_10CM", "0.0"))
GRIPPER_OPEN = np.array([GRIPPER_OPEN_JOINT_AT_10CM, GRIPPER_OPEN_JOINT_AT_10CM], dtype=float)
# Coordinate-only mode cannot infer object width. Tune this value if the object slips or is crushed.
# You can override this globally with COORD_ONLY_CLOSED_JOINT or per ROS command with
# gripper_close_joint / gripper_width_m. In this gripper model, 0.0 is open and
# about 0.5 is strongly closed.
GRIPPER_CLOSE_AT_ZERO_WIDTH = float(os.environ.get("GRIPPER_CLOSE_AT_ZERO_WIDTH", "0.50"))
GRIPPER_CLOSE_AT_MAX_WIDTH = float(os.environ.get("GRIPPER_CLOSE_AT_MAX_WIDTH", "0.12"))
GRIPPER_CLOSE_MIN = float(os.environ.get("GRIPPER_CLOSE_MIN", "0.08"))
GRIPPER_CLOSE_MAX = float(os.environ.get("GRIPPER_CLOSE_MAX", "0.50"))
GRIPPER_OPEN_WIDTH_M = float(os.environ.get("GRIPPER_OPEN_WIDTH_M", "0.10"))
GRIPPER_CONTACT_MARGIN_M = contact_margin_from_env(os.environ)
M0609_TARGET_OBJECT_WIDTH_M = float(os.environ.get("M0609_TARGET_OBJECT_WIDTH_M", "0.075"))
_DEFAULT_COORD_ONLY_CLOSED_JOINT = width_to_close_joint(
    M0609_TARGET_OBJECT_WIDTH_M,
    open_width_m=GRIPPER_OPEN_WIDTH_M,
    open_joint=GRIPPER_OPEN_JOINT_AT_10CM,
    close_at_zero_width=GRIPPER_CLOSE_AT_ZERO_WIDTH,
    close_at_max_width=GRIPPER_CLOSE_AT_MAX_WIDTH,
    close_min=GRIPPER_CLOSE_MIN,
    close_max=GRIPPER_CLOSE_MAX,
    contact_margin_m=GRIPPER_CONTACT_MARGIN_M,
)
COORD_ONLY_CLOSED_JOINT = float(
    os.environ.get("COORD_ONLY_CLOSED_JOINT", f"{_DEFAULT_COORD_ONLY_CLOSED_JOINT:.6f}")
)
GRIPPER_CLOSE = np.array([COORD_ONLY_CLOSED_JOINT, COORD_ONLY_CLOSED_JOINT], dtype=float)
GRIPPER_DELTA = np.array([-0.5, -0.5], dtype=float)
GRIPPER_COMMAND_HOLD_STEPS = int(os.environ.get("GRIPPER_COMMAND_HOLD_STEPS", "30"))
MANUAL_STATUS_HOLD_SEC = float(os.environ.get("M0609_MANUAL_STATUS_HOLD_SEC", "5.0"))

EE_OFFSET_Z_M = float(os.environ.get("EE_OFFSET_Z_M", "0.22"))
EE_OFFSET = np.array([0.0, 0.0, EE_OFFSET_Z_M], dtype=float)
END_EFFECTOR_INITIAL_HEIGHT = float(os.environ.get("END_EFFECTOR_INITIAL_HEIGHT", "1.10"))

EVENTS_DT = [
    float(os.environ.get("EVENT_DT_0", "0.006")),
    float(os.environ.get("EVENT_DT_1", "0.002")),
    float(os.environ.get("EVENT_DT_2", "0.012")),
    float(os.environ.get("EVENT_DT_3", "0.06")),
    float(os.environ.get("EVENT_DT_4", "0.002")),
    float(os.environ.get("EVENT_DT_5", "0.004")),
    float(os.environ.get("EVENT_DT_6", "0.0015")),
    float(os.environ.get("EVENT_DT_7", "1")),
    float(os.environ.get("EVENT_DT_8", "0.006")),
    float(os.environ.get("EVENT_DT_9", "0.06")),
]

PICK_LOAD_COMMAND_FILE = Path(os.environ.get("PICK_LOAD_COMMAND_FILE", "/tmp/m0609_pick_load_command.json"))
PICK_LOAD_STATUS_FILE = Path(os.environ.get("PICK_LOAD_STATUS_FILE", "/tmp/m0609_pick_load_status.json"))
PICK_LOAD_WAIT_FOR_COMMAND = os.environ.get("PICK_LOAD_WAIT_FOR_COMMAND", "1").lower() in ("1", "true", "yes", "on")
PICK_LOAD_AUTO_PLAY = os.environ.get("PICK_LOAD_AUTO_PLAY", "1").lower() in ("1", "true", "yes", "on")

# Coordinate interpretation.
# Default and recommended mode: WORLD.
# - start/end are interpreted as USD stage world coordinates and are passed through
#   to PickPlaceController without converting to the robot/base local frame.
# - robot-local conversion is available only as an explicit debug/compatibility option.
COORD_INPUT_FRAME = os.environ.get("COORD_INPUT_FRAME", "world").strip().lower()
if COORD_INPUT_FRAME not in ("world", "robot_local", "base", "base_link"):
    raise RuntimeError(
        f"Unsupported COORD_INPUT_FRAME={COORD_INPUT_FRAME!r}. "
        "Use 'world' or 'robot_local'."
    )
COORD_INPUT_FRAME_IS_WORLD = COORD_INPUT_FRAME == "world"

# Keep RMPFlow / motion-policy base pose synchronized to the robot's real USD world pose.
# This is the key part that makes the ROBOT ARM motion calculation use the same WORLD
# coordinate frame as the incoming start/end targets. Without this, some controller
# stacks may assume the robot base is at the origin and the world targets look like
# robot-local targets.
SYNC_MOTION_POLICY_BASE_TO_WORLD = os.environ.get(
    "SYNC_MOTION_POLICY_BASE_TO_WORLD", "1"
).lower() in ("1", "true", "yes", "on")
SYNC_MOTION_POLICY_BASE_EVERY_STEP = os.environ.get(
    "SYNC_MOTION_POLICY_BASE_EVERY_STEP", "1"
).lower() in ("1", "true", "yes", "on")
SYNC_MOTION_POLICY_DEBUG = os.environ.get(
    "SYNC_MOTION_POLICY_DEBUG", "1"
).lower() in ("1", "true", "yes", "on")

# 0: start/end are gripper/object-center target points in the selected frame.
# 1: start/end are bottom/contact points in the selected frame, so z is lifted.
COORD_INPUT_IS_BOTTOM = os.environ.get("COORD_INPUT_IS_BOTTOM", "0").lower() in ("1", "true", "yes", "on")
COORD_OBJECT_HEIGHT_M = float(os.environ.get("COORD_OBJECT_HEIGHT_M", "0.08"))
COORD_DROP_RELEASE_HEIGHT_M = float(os.environ.get("COORD_DROP_RELEASE_HEIGHT_M", "0.03"))
COORD_PICK_Z_OFFSET_M = float(os.environ.get("COORD_PICK_Z_OFFSET_M", "0.0"))
COORD_DROP_Z_OFFSET_M = float(os.environ.get("COORD_DROP_Z_OFFSET_M", "0.0"))

SEPARATE_DESCENT_AND_GRIP = os.environ.get("SEPARATE_DESCENT_AND_GRIP", "1").lower() in ("1", "true", "yes", "on")
PICK_SETTLE_HOLD_SEC = float(os.environ.get("PICK_SETTLE_HOLD_SEC", "0.35"))
PICK_SETTLE_MAX_WAIT_SEC = float(os.environ.get("PICK_SETTLE_MAX_WAIT_SEC", "2.0"))
PICK_SETTLE_XY_TOL_M = float(os.environ.get("PICK_SETTLE_XY_TOL_M", "0.035"))
PICK_SETTLE_Z_TOL_M = float(os.environ.get("PICK_SETTLE_Z_TOL_M", "0.045"))
GRIP_SETTLE_HOLD_SEC = float(os.environ.get("GRIP_SETTLE_HOLD_SEC", "0.45"))
RELEASE_FORCE_OPEN_GRIPPER = os.environ.get("RELEASE_FORCE_OPEN_GRIPPER", "1").lower() in ("1", "true", "yes", "on")
RELEASE_OPEN_EVENT = int(os.environ.get("RELEASE_OPEN_EVENT", "7"))
RELEASE_OPEN_HOLD_STEPS = int(os.environ.get("RELEASE_OPEN_HOLD_STEPS", "60"))
POST_DROP_SETTLE_STEPS = int(os.environ.get("POST_DROP_SETTLE_STEPS", "45"))

SAFE_GRIP_PHYSICS_ENABLED = os.environ.get("SAFE_GRIP_PHYSICS_ENABLED", "1").lower() in ("1", "true", "yes", "on")
FINGER_STATIC = float(os.environ.get("FINGER_STATIC", "2.5"))
FINGER_DYNAMIC = float(os.environ.get("FINGER_DYNAMIC", "2.0"))
TARGET_STATIC = float(os.environ.get("TARGET_STATIC", "2.0"))
TARGET_DYNAMIC = float(os.environ.get("TARGET_DYNAMIC", "1.5"))
CONTACT_RESTITUTION = float(os.environ.get("CONTACT_RESTITUTION", "0.0"))
M0609_TEDDY_MASS_KG = float(os.environ.get("M0609_TEDDY_MASS_KG", os.environ.get("TEDDY_BEAR_MASS", "0.06")))
M0609_TEDDY_TARGET_WIDTH_M = float(os.environ.get("M0609_TEDDY_TARGET_WIDTH_M", "0.075"))
M0609_TEDDY_PROXY_SHRINK_M = float(os.environ.get("M0609_TEDDY_PROXY_SHRINK_M", "0.002"))
M0609_TEDDY_PROXY_HEIGHT_M = float(os.environ.get("M0609_TEDDY_PROXY_HEIGHT_M", M0609_TEDDY_TARGET_WIDTH_M))
M0609_TEDDY_TARGET_PRIM_PATHS = [
    item.strip()
    for item in os.environ.get(
        "M0609_TEDDY_TARGET_PRIMS",
        ",".join(
            f"/World/Beta_map/warehouse_prj_1/object/teddy_bear/teddy_bear_from_pencil_{index}"
            for index in range(27, 31)
        ),
    ).split(",")
    if item.strip()
]

# -----------------------------------------------------------------------------
# ROS arm joint command support
# -----------------------------------------------------------------------------
# These commands control only the M0609 arm joints 1~6. Gripper joints are kept as-is.
# Command values are interpreted as degrees by default because that is easier from terminal.
# Use --arm-joints-rad / --joint-rad or unit=rad when sending radians.
ARM_JOINT_COMMAND_UNIT = os.environ.get("ARM_JOINT_COMMAND_UNIT", "deg").strip().lower()
if ARM_JOINT_COMMAND_UNIT not in ("deg", "degree", "degrees", "rad", "radian", "radians"):
    raise RuntimeError("ARM_JOINT_COMMAND_UNIT must be 'deg' or 'rad'")
ARM_JOINT_COMMAND_STEPS = int(os.environ.get("ARM_JOINT_COMMAND_STEPS", "60"))
ARM_JOINT_COMMAND_STEP_RENDER = os.environ.get("ARM_JOINT_COMMAND_STEP_RENDER", "1").lower() in ("1", "true", "yes", "on")
ARM_JOINT_POSITION_READ_RETRIES = int(os.environ.get("ARM_JOINT_POSITION_READ_RETRIES", "5"))
ARM_JOINT_NAMES_ENV = [
    item.strip()
    for item in os.environ.get("ARM_JOINT_NAMES", "").split(",")
    if item.strip()
]
ARM_JOINT_ALLOW_INFER = os.environ.get("ARM_JOINT_ALLOW_INFER", "0").lower() in ("1", "true", "yes", "on")
DISABLE_OTHER_ARTICULATIONS = os.environ.get(
    "DISABLE_OTHER_ARTICULATIONS",
    os.environ.get("DISABLE_NON_M0609_ARTICULATIONS", "1"),
).lower() in ("1", "true", "yes", "on")

ARM_JOINT_COMMAND_MODES = {
    "joint_control", "joint", "joints", "set_joint", "set_joints",
    "arm_joint", "arm_joints", "arm_joint_control", "joint_only",
}
ARM_JOINT_QUERY_MODES = {"get_joints", "query_joints", "read_joints", "joint_status"}
PICK_CLOSE_ONLY_MODES = {"pick_close_only", "pick_only", "close_at_pick", "pick_and_close"}



def _format_np(arr, precision=4):
    return np.array2string(np.asarray(arr, dtype=float), precision=precision, suppress_small=True)


def _first_present(payload: dict, names):
    for name in names:
        if name in payload and payload[name] is not None:
            return payload[name]
    return None


def gripper_width_to_close_joint(width_m) -> float:
    """Convert target finger gap width [m] to the simulated close joint value.

    Approximate model used here:
      - width = GRIPPER_OPEN_WIDTH_M, joint = GRIPPER_OPEN_JOINT_AT_10CM, usually 0.0
      - width = 0.0, joint = GRIPPER_CLOSE_AT_ZERO_WIDTH, usually 0.5
      - width = GRIPPER_OPEN_WIDTH_M as an object jaw width still closes to
        GRIPPER_CLOSE_AT_MAX_WIDTH, matching the safe-grip asset example.
      - GRIPPER_CONTACT_MARGIN_M subtracts a small gap so the fingers close
        slightly deeper than the measured object width.
    """
    return width_to_close_joint(
        width_m,
        open_width_m=GRIPPER_OPEN_WIDTH_M,
        open_joint=GRIPPER_OPEN_JOINT_AT_10CM,
        close_at_zero_width=GRIPPER_CLOSE_AT_ZERO_WIDTH,
        close_at_max_width=GRIPPER_CLOSE_AT_MAX_WIDTH,
        close_min=GRIPPER_CLOSE_MIN,
        close_max=GRIPPER_CLOSE_MAX,
        contact_margin_m=GRIPPER_CONTACT_MARGIN_M,
    )


def gripper_width_status_from_payload(payload: dict) -> dict:
    direct_value = _first_present(payload, [
        "gripper_close_joints", "gripper_joint_positions", "gripper_link_values",
        "gripper_link_joints", "gripper_joints", "gripper_finger_joints",
        "gripper_close_joint", "close_joint", "closed_joint",
        "gripper_joint", "gripper_close",
    ])
    if direct_value is not None:
        return {}

    width_m = _first_present(payload, ["gripper_width_m", "gripper_gap_m", "gripper_opening_m"])
    if width_m is None:
        width_mm = _first_present(payload, ["gripper_width_mm", "gripper_gap_mm", "gripper_opening_mm"])
        if width_mm is None:
            return {}
        requested_width_m = float(width_mm) / 1000.0
    else:
        requested_width_m = float(width_m)

    effective_width = effective_gripper_width_m(
        requested_width_m,
        open_width_m=GRIPPER_OPEN_WIDTH_M,
        contact_margin_m=GRIPPER_CONTACT_MARGIN_M,
    )
    return {
        "requested_gripper_width_m": requested_width_m,
        "effective_gripper_width_m": effective_width,
        "gripper_contact_margin_m": GRIPPER_CONTACT_MARGIN_M,
    }


def _parse_gripper_pair(value, label="gripper joints") -> np.ndarray:
    """Parse two gripper joint/link values from list, JSON string, or comma text."""
    if isinstance(value, np.ndarray):
        arr = value.astype(float).reshape(-1)
    elif isinstance(value, (list, tuple)):
        arr = np.array(value, dtype=float).reshape(-1)
    else:
        raw = str(value).strip()
        try:
            loaded = json.loads(raw)
            arr = np.array(loaded, dtype=float).reshape(-1)
        except Exception:
            raw = raw.replace("[", "").replace("]", "").replace("(", "").replace(")", "")
            raw = raw.replace(";", ",").replace(" ", ",")
            parts = [p for p in raw.split(",") if p != ""]
            arr = np.array([float(p) for p in parts], dtype=float).reshape(-1)
    if arr.size == 1:
        arr = np.array([float(arr[0]), float(arr[0])], dtype=float)
    if arr.size < 2 or not np.all(np.isfinite(arr[:2])):
        raise RuntimeError(f"{label} must contain one or two finite values. got={value!r}")
    return np.clip(arr[:2].astype(float), GRIPPER_CLOSE_MIN, GRIPPER_CLOSE_MAX)


def parse_gripper_close_from_payload(payload: dict):
    """Return (close_positions, source_label) from a ROS/file command payload.

    Supported JSON fields:
      - gripper_close_joints, gripper_joint_positions, gripper_link_values: two values [left, right]
      - gripper_close_joint, close_joint, gripper_joint: one direct joint target copied to both fingers
      - gripper_width_m, gripper_gap_m, gripper_opening_m: target finger gap in meters
      - gripper_width_mm, gripper_gap_mm: target finger gap in millimeters
    If nothing is supplied, the global GRIPPER_CLOSE is used.
    """
    pair_value = _first_present(payload, [
        "gripper_close_joints", "gripper_joint_positions", "gripper_link_values",
        "gripper_link_joints", "gripper_joints", "gripper_finger_joints",
    ])
    if pair_value is not None:
        return _parse_gripper_pair(pair_value, label="gripper_close_joints"), "joint_pair"

    joint_value = _first_present(payload, [
        "gripper_close_joint", "close_joint", "closed_joint",
        "gripper_joint", "gripper_close",
    ])
    if joint_value is not None:
        if isinstance(joint_value, (list, tuple, np.ndarray)):
            return _parse_gripper_pair(joint_value, label="gripper_close"), "joint_pair"
        value = float(joint_value)
        if not np.isfinite(value):
            raise RuntimeError(f"gripper_close_joint must be finite. got={joint_value!r}")
        value = float(np.clip(value, GRIPPER_CLOSE_MIN, GRIPPER_CLOSE_MAX))
        return np.array([value, value], dtype=float), "joint"

    width_m = _first_present(payload, ["gripper_width_m", "gripper_gap_m", "gripper_opening_m"])
    if width_m is not None:
        value = gripper_width_to_close_joint(float(width_m))
        return np.array([value, value], dtype=float), "width_m_minus_margin"

    width_mm = _first_present(payload, ["gripper_width_mm", "gripper_gap_mm", "gripper_opening_mm"])
    if width_mm is not None:
        value = gripper_width_to_close_joint(float(width_mm) / 1000.0)
        return np.array([value, value], dtype=float), "width_mm_minus_margin"

    return GRIPPER_CLOSE.copy(), "default"


def _parse_float_array(value, label="array") -> np.ndarray:
    """Parse a numeric list from list/tuple/ndarray, JSON text, or comma/space text."""
    if isinstance(value, np.ndarray):
        arr = value.astype(float).reshape(-1)
    elif isinstance(value, (list, tuple)):
        arr = np.array(value, dtype=float).reshape(-1)
    else:
        raw = str(value).strip()
        try:
            loaded = json.loads(raw)
            arr = np.array(loaded, dtype=float).reshape(-1)
        except Exception:
            raw = raw.replace("[", "").replace("]", "").replace("(", "").replace(")", "")
            raw = raw.replace(";", ",").replace(" ", ",")
            arr = np.array([float(x) for x in raw.split(",") if x != ""], dtype=float).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"{label} must be finite numeric values. value={value!r}")
    return arr.astype(float)


def _angle_values_to_radians(values, unit: str | None = None) -> np.ndarray:
    unit = (unit or ARM_JOINT_COMMAND_UNIT or "deg").strip().lower()
    arr = _parse_float_array(values, label="joint angle values")
    if unit in ("deg", "degree", "degrees"):
        return np.deg2rad(arr)
    if unit in ("rad", "radian", "radians"):
        return arr
    raise RuntimeError(f"Unsupported joint angle unit={unit!r}. Use 'deg' or 'rad'.")


def _get_robot_dof_names(robot):
    try:
        return list(robot.dof_names)
    except Exception:
        return []


def get_arm_joint_indices(robot):
    """Return articulation indices for M0609 arm joints 1~6.

    If ARM_JOINT_NAMES is set, those names are used in order. Otherwise the
    M0609 default joint_1~joint_6 names are required.
    """
    dof_names = _get_robot_dof_names(robot)
    if not dof_names:
        raise RuntimeError("robot.dof_names is empty; robot may not be initialized")

    if ARM_JOINT_NAMES_ENV:
        indices = []
        missing = []
        for name in ARM_JOINT_NAMES_ENV:
            if name in dof_names:
                indices.append(dof_names.index(name))
            else:
                missing.append(name)
        if missing:
            raise RuntimeError(f"ARM_JOINT_NAMES not found in robot.dof_names: {missing}; dof_names={dof_names}")
        if len(indices) != 6:
            raise RuntimeError(f"ARM_JOINT_NAMES must contain exactly 6 names. got={ARM_JOINT_NAMES_ENV}")
        return indices

    if all(name in dof_names for name in DEFAULT_ARM_JOINT_NAMES):
        return [dof_names.index(name) for name in DEFAULT_ARM_JOINT_NAMES]

    if not ARM_JOINT_ALLOW_INFER:
        raise RuntimeError(
            f"M0609 arm joints {DEFAULT_ARM_JOINT_NAMES} were not found in robot.dof_names={dof_names}. "
            "The articulation view may be bound to another robot. Restart Isaac after applying the "
            "articulation-isolation patch, or set ARM_JOINT_NAMES='joint_1,joint_2,joint_3,joint_4,joint_5,joint_6'. "
            "Set ARM_JOINT_ALLOW_INFER=1 only for legacy USDs whose arm joint names differ."
        )

    gripper_name_set = set(GRIPPER_JOINTS)
    indices = []
    for i, name in enumerate(dof_names):
        low = str(name).lower()
        is_gripper = (
            name in gripper_name_set
            or "finger" in low
            or "knuckle" in low
            or "gripper" in low
        )
        if not is_gripper:
            indices.append(i)
        if len(indices) >= 6:
            break
    if len(indices) < 6:
        raise RuntimeError(
            f"Could not infer six M0609 arm joints from dof_names={dof_names}. "
            "Set ARM_JOINT_NAMES='joint_1,joint_2,...,joint_6' to override."
        )
    return indices[:6]


def _coerce_robot_joint_positions(raw, expected_count=0, source="joint positions"):
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 0:
        raise RuntimeError(f"{source} returned a scalar; expected a joint position vector")
    arr = arr.reshape(-1)
    if arr.size == 0:
        return None
    if expected_count and arr.size < expected_count:
        raise RuntimeError(
            f"{source} returned {arr.size} values, but robot.dof_names has "
            f"{expected_count} entries"
        )
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"{source} returned non-finite values: {arr}")
    return arr


def _read_robot_joint_positions(robot, world=None, retries=0, label="joint positions"):
    """Read articulation joint positions with Isaac timing/fallback handling."""
    dof_names = _get_robot_dof_names(robot)
    expected_count = len(dof_names)
    attempts = max(0, int(retries)) + 1
    last_error = None

    for attempt in range(attempts):
        getter = getattr(robot, "get_joint_positions", None)
        if callable(getter):
            try:
                positions = _coerce_robot_joint_positions(
                    getter(),
                    expected_count=expected_count,
                    source="robot.get_joint_positions()",
                )
                if positions is not None:
                    return positions
            except Exception as exc:
                last_error = str(exc)

        state_getter = getattr(robot, "get_joints_state", None)
        if callable(state_getter):
            try:
                state = state_getter()
                raw_positions = (
                    state.get("positions")
                    if isinstance(state, dict)
                    else getattr(state, "positions", None)
                )
                positions = _coerce_robot_joint_positions(
                    raw_positions,
                    expected_count=expected_count,
                    source="robot.get_joints_state().positions",
                )
                if positions is not None:
                    return positions
            except Exception as exc:
                last_error = str(exc)

        if world is not None and attempt < attempts - 1:
            try:
                world.step(render=ARM_JOINT_COMMAND_STEP_RENDER)
            except Exception as exc:
                last_error = f"world.step while reading joints failed: {exc}"

    detail = f" Last error: {last_error}" if last_error else ""
    raise RuntimeError(
        f"Could not read robot joint positions for {label}; "
        "the articulation may not be initialized or the Isaac world may not be playing."
        f"{detail}"
    )


def get_arm_joint_status(robot) -> dict:
    current = _read_robot_joint_positions(robot, label="joint status")
    dof_names = _get_robot_dof_names(robot)
    arm_indices = get_arm_joint_indices(robot)
    arm_rad = current[arm_indices]
    arm_deg = np.rad2deg(arm_rad)
    return {
        "dof_names": dof_names,
        "arm_joint_indices": arm_indices,
        "arm_joint_names": [dof_names[i] for i in arm_indices],
        "arm_joints_rad": arm_rad.tolist(),
        "arm_joints_deg": arm_deg.tolist(),
        "full_joint_positions_rad": current.tolist(),
    }


def get_gripper_command_joint_indices(robot) -> list[int]:
    dof_names = _get_robot_dof_names(robot)
    indices = []
    missing = []
    for name in GRIPPER_JOINTS:
        if name in dof_names:
            indices.append(dof_names.index(name))
        else:
            missing.append(name)
    if missing:
        raise RuntimeError(
            f"GRIPPER_JOINTS not found in robot.dof_names: {missing}; "
            f"dof_names={dof_names}"
        )
    return indices


def get_observed_gripper_joint_indices(robot) -> list[int]:
    dof_names = _get_robot_dof_names(robot)
    configured = set(GRIPPER_JOINTS)
    indices = []
    for index, name in enumerate(dof_names):
        low = str(name).lower()
        if name in configured or "finger" in low or "knuckle" in low or "gripper" in low:
            indices.append(index)
    return indices


def get_gripper_joint_status(robot, world=None, target_positions=None) -> dict:
    current = _read_robot_joint_positions(
        robot,
        world=world,
        retries=ARM_JOINT_POSITION_READ_RETRIES,
        label="gripper joint status",
    )
    dof_names = _get_robot_dof_names(robot)
    command_indices = get_gripper_command_joint_indices(robot)
    observed_indices = get_observed_gripper_joint_indices(robot)

    status = {
        "dof_names": dof_names,
        "gripper_joint_indices": command_indices,
        "gripper_joint_names": [dof_names[i] for i in command_indices],
        "current_gripper_joints_rad": current[command_indices].tolist(),
        "observed_gripper_joint_indices": observed_indices,
        "observed_gripper_joint_names": [dof_names[i] for i in observed_indices],
        "observed_gripper_joints_rad": current[observed_indices].tolist(),
        "full_joint_positions_rad": current.tolist(),
    }
    if target_positions is not None:
        status["target_gripper_joints_rad"] = np.array(
            target_positions,
            dtype=float,
        ).reshape(-1).tolist()
    return status


def apply_gripper_joint_command(robot, world, close_positions, hold_steps: int) -> dict:
    positions = configure_gripper_close(robot, close_positions)
    joint_indices = np.array(get_gripper_command_joint_indices(robot), dtype=np.int32)
    warnings = []

    for _ in range(max(1, int(hold_steps))):
        applied = False
        try:
            robot.gripper.set_joint_positions(positions)
            applied = True
        except Exception as exc:
            message = f"gripper.set_joint_positions failed: {exc}"
            if message not in warnings:
                warnings.append(message)

        try:
            robot.set_joint_positions(positions, joint_indices=joint_indices)
            applied = True
        except Exception as exc:
            message = f"robot.set_joint_positions gripper DOFs failed: {exc}"
            if message not in warnings:
                warnings.append(message)

        if not applied:
            raise RuntimeError("; ".join(warnings) or "gripper command was not applied")

        world.step(render=True)

    status = get_gripper_joint_status(
        robot,
        world=world,
        target_positions=positions,
    )
    if warnings:
        status["gripper_set_warnings"] = warnings
    return status


def _parse_single_arm_joint_payload(payload: dict):
    """Parse one-joint command. Returns (arm_joint_number_1_to_6, value_rad) or None."""
    joint_index = _first_present(payload, ["joint_index", "joint", "arm_joint_index", "arm_joint", "joint_number"])
    joint_name = _first_present(payload, ["joint_name", "arm_joint_name"])

    value = _first_present(payload, ["joint_value", "value", "angle", "joint_angle"])
    unit = _first_present(payload, ["unit", "angle_unit", "joint_unit"])

    value_deg = _first_present(payload, ["joint_deg", "angle_deg", "deg"])
    if value_deg is not None:
        value = value_deg
        unit = "deg"

    value_rad = _first_present(payload, ["joint_rad", "angle_rad", "rad"])
    if value_rad is not None:
        value = value_rad
        unit = "rad"

    if joint_index is None and joint_name is None and value is None:
        return None
    if value is None:
        raise RuntimeError("single joint command requires joint value: joint_value/joint_deg/joint_rad")
    if joint_index is None and joint_name is None:
        raise RuntimeError("single joint command requires joint_index 1~6 or joint_name")

    angle_rad = float(_angle_values_to_radians([value], unit=unit)[0])
    if joint_index is not None:
        idx = int(joint_index)
        if idx < 1 or idx > 6:
            raise RuntimeError(f"joint_index must be 1~6. got={joint_index!r}")
        return {"kind": "single_index", "joint_index_1based": idx, "joint_name": None, "value_rad": angle_rad}

    return {"kind": "single_name", "joint_index_1based": None, "joint_name": str(joint_name), "value_rad": angle_rad}


def parse_arm_joint_command_payload(payload: dict) -> dict:
    """Parse ROS/file payload for arm joint control.

    Supported JSON examples:
      {"mode":"joint_control", "arm_joints_deg":[0,-20,35,0,45,0]}
      {"mode":"joint_control", "arm_joints_rad":[0,-0.35,0.61,0,0.78,0]}
      {"mode":"joint_control", "joint_index":3, "joint_deg":45}
      {"mode":"joint_control", "joint_name":"joint_3", "joint_rad":0.785}
    """
    mode = str(payload.get("mode") or "joint_control").strip().lower()
    steps = int(payload.get("steps") or payload.get("joint_steps") or ARM_JOINT_COMMAND_STEPS)
    steps = max(1, steps)

    all_deg = _first_present(payload, ["arm_joints_deg", "joints_deg", "joint_positions_deg"])
    if all_deg is not None:
        values_rad = _angle_values_to_radians(all_deg, unit="deg")
        if values_rad.size != 6:
            raise RuntimeError(f"arm_joints_deg must contain exactly 6 values. got={all_deg!r}")
        return {"mode": mode, "type": "all", "values_rad": values_rad, "unit": "deg", "steps": steps}

    all_rad = _first_present(payload, ["arm_joints_rad", "joints_rad", "joint_positions_rad"])
    if all_rad is not None:
        values_rad = _angle_values_to_radians(all_rad, unit="rad")
        if values_rad.size != 6:
            raise RuntimeError(f"arm_joints_rad must contain exactly 6 values. got={all_rad!r}")
        return {"mode": mode, "type": "all", "values_rad": values_rad, "unit": "rad", "steps": steps}

    all_generic = _first_present(payload, ["arm_joint_positions", "arm_joints", "joint_positions", "joints"])
    if all_generic is not None:
        unit = _first_present(payload, ["unit", "angle_unit", "joint_unit"]) or ARM_JOINT_COMMAND_UNIT
        values_rad = _angle_values_to_radians(all_generic, unit=unit)
        if values_rad.size != 6:
            raise RuntimeError(f"arm_joint_positions/joints must contain exactly 6 values. got={all_generic!r}")
        return {"mode": mode, "type": "all", "values_rad": values_rad, "unit": unit, "steps": steps}

    single = _parse_single_arm_joint_payload(payload)
    if single is not None:
        single["mode"] = mode
        single["type"] = "single"
        single["steps"] = steps
        return single

    raise RuntimeError(
        "joint_control command requires either six values "
        "(arm_joints_deg/arm_joints_rad/arm_joint_positions) or "
        "one value (joint_index + joint_deg/joint_rad)."
    )


def apply_arm_joint_command(robot, world, payload: dict) -> dict:
    """Apply one/all M0609 arm joint command while preserving gripper DOFs."""
    command = parse_arm_joint_command_payload(payload)
    current = _read_robot_joint_positions(
        robot,
        world=world,
        retries=ARM_JOINT_POSITION_READ_RETRIES,
        label="before joint command",
    )
    target = current.copy()
    dof_names = _get_robot_dof_names(robot)
    arm_indices = get_arm_joint_indices(robot)
    arm_names = [dof_names[i] for i in arm_indices]

    if command["type"] == "all":
        values_rad = np.array(command["values_rad"], dtype=float)
        target[arm_indices] = values_rad
        selected = [1, 2, 3, 4, 5, 6]
    elif command["type"] == "single":
        if command.get("kind") == "single_name":
            name = command["joint_name"]
            if name not in dof_names:
                raise RuntimeError(f"joint_name={name!r} not found in dof_names={dof_names}")
            articulation_idx = dof_names.index(name)
            if articulation_idx not in arm_indices:
                raise RuntimeError(f"joint_name={name!r} is not one of the inferred arm joints {arm_names}")
            selected_idx = arm_indices.index(articulation_idx) + 1
        else:
            selected_idx = int(command["joint_index_1based"])
            articulation_idx = arm_indices[selected_idx - 1]
        target[articulation_idx] = float(command["value_rad"])
        selected = [selected_idx]
    else:
        raise RuntimeError(f"Unsupported arm joint command type: {command['type']!r}")

    steps = int(command.get("steps", ARM_JOINT_COMMAND_STEPS))
    steps = max(1, steps)
    start = current.copy()
    for step in range(1, steps + 1):
        alpha = float(step) / float(steps)
        q = start * (1.0 - alpha) + target * alpha
        robot.set_joint_positions(
            q[arm_indices],
            joint_indices=np.array(arm_indices, dtype=np.int32),
        )
        world.step(render=ARM_JOINT_COMMAND_STEP_RENDER)

    final_q = _read_robot_joint_positions(
        robot,
        world=world,
        retries=ARM_JOINT_POSITION_READ_RETRIES,
        label="after joint command",
    )
    return {
        "mode": command.get("mode", "joint_control"),
        "selected_arm_joints": selected,
        "arm_joint_indices": arm_indices,
        "arm_joint_names": arm_names,
        "target_arm_joints_rad": target[arm_indices].tolist(),
        "target_arm_joints_deg": np.rad2deg(target[arm_indices]).tolist(),
        "current_arm_joints_rad": final_q[arm_indices].tolist(),
        "current_arm_joints_deg": np.rad2deg(final_q[arm_indices]).tolist(),
        "full_joint_positions_rad": final_q.tolist(),
        "steps": steps,
    }


def _np3(v):
    return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=float)


def _parse_vec3(value, label="vec3"):
    if isinstance(value, np.ndarray):
        arr = value.astype(float).reshape(-1)
    elif isinstance(value, (list, tuple)):
        arr = np.array(value, dtype=float).reshape(-1)
    else:
        raw = str(value).strip().replace("[", "").replace("]", "").replace("(", "").replace(")", "")
        raw = raw.replace(";", ",").replace(" ", ",")
        arr = np.array([float(x) for x in raw.split(",") if x != ""], dtype=float).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"{label} must be a finite xyz vector. value={value!r}")
    return arr


def get_prim_world_matrix(prim_path: str):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found for world transform: {prim_path}")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    return cache.GetLocalToWorldTransform(prim)


def get_prim_world_xyz(prim_path: str) -> np.ndarray:
    mat = get_prim_world_matrix(prim_path)
    return _np3(mat.ExtractTranslation())


def robot_local_to_world_xyz(local_xyz, frame_prim_path: str | None = None) -> np.ndarray:
    frame_path = frame_prim_path or ARTICULATION_ROOT_PRIM_PATH
    mat = get_prim_world_matrix(frame_path)
    p = Gf.Vec3d(float(local_xyz[0]), float(local_xyz[1]), float(local_xyz[2]))
    return _np3(mat.Transform(p))


def world_to_robot_local_xyz(world_xyz, frame_prim_path: str | None = None) -> np.ndarray:
    frame_path = frame_prim_path or ARTICULATION_ROOT_PRIM_PATH
    mat = get_prim_world_matrix(frame_path).GetInverse()
    p = Gf.Vec3d(float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]))
    return _np3(mat.Transform(p))


def get_prim_world_pose_wxyz(prim_path: str):
    """Return prim world pose as position xyz and quaternion wxyz."""
    mat = get_prim_world_matrix(prim_path)
    pos = _np3(mat.ExtractTranslation())
    quat = mat.ExtractRotationQuat()
    imag = quat.GetImaginary()
    quat_wxyz = np.array([quat.GetReal(), imag[0], imag[1], imag[2]], dtype=float)
    return pos, quat_wxyz


def _maybe_get_attr(obj, attr_name: str):
    try:
        return getattr(obj, attr_name)
    except Exception:
        return None


def sync_motion_policy_base_to_world(controller, *, verbose: bool = False):
    """Synchronize all reachable motion-policy/RMPFlow base poses to USD WORLD.

    The command start/end coordinates are already USD stage WORLD coordinates.
    To make the IK/RMPFlow side solve in the same frame, the motion policy must
    know the robot base_link's current world pose. This function searches the
    PickPlaceController / nested cspace controller objects for any object exposing
    set_robot_base_pose(...) and calls it with ARTICULATION_ROOT_PRIM_PATH's world pose.
    """
    if not SYNC_MOTION_POLICY_BASE_TO_WORLD:
        return []

    base_pos, base_quat_wxyz = get_prim_world_pose_wxyz(ARTICULATION_ROOT_PRIM_PATH)

    # Targeted traversal: enough for PickPlaceController -> RMPFlowController -> MotionPolicy/RmpFlow
    # without walking huge Kit/Omni objects.
    child_attrs = (
        "_cspace_controller", "cspace_controller",
        "_motion_policy_controller", "motion_policy_controller",
        "_articulation_motion_policy", "articulation_motion_policy",
        "_motion_policy", "motion_policy",
        "_rmpflow", "rmpflow",
        "_policy", "policy",
        "_controller", "controller",
    )

    queue = [("controller", controller)]
    visited = set()
    synced = []

    while queue:
        name, obj = queue.pop(0)
        if obj is None:
            continue
        obj_id = id(obj)
        if obj_id in visited:
            continue
        visited.add(obj_id)

        setter = _maybe_get_attr(obj, "set_robot_base_pose")
        if callable(setter):
            ok = False
            last_exc = None
            for call in (
                lambda: setter(robot_position=base_pos, robot_orientation=base_quat_wxyz),
                lambda: setter(base_pos, base_quat_wxyz),
                lambda: setter(np.array(base_pos, dtype=float), np.array(base_quat_wxyz, dtype=float)),
            ):
                try:
                    call()
                    ok = True
                    break
                except Exception as exc:
                    last_exc = exc
            if ok:
                synced.append(name)
            elif verbose:
                print(f"  [WORLD BASE SYNC WARN] {name}.set_robot_base_pose failed: {last_exc}")

        for attr in child_attrs:
            child = _maybe_get_attr(obj, attr)
            if child is not None and id(child) not in visited:
                queue.append((f"{name}.{attr}", child))

    if verbose:
        print("  [WORLD BASE SYNC] motion policy base synchronized to USD world")
        print(f"    base prim       = {ARTICULATION_ROOT_PRIM_PATH}")
        print(f"    base WORLD xyz  = {_format_np(base_pos)}")
        print(f"    base WORLD quat = {_format_np(base_quat_wxyz)}")
        print(f"    synced objects  = {synced if synced else 'none found'}")

    return synced


def _has_api_safe(prim, api_cls):
    try:
        return bool(prim.IsValid() and prim.HasAPI(api_cls))
    except Exception:
        return False


def _remove_api_safe(prim, api_cls, label: str):
    if not prim.IsValid():
        return False
    try:
        if prim.HasAPI(api_cls):
            prim.RemoveAPI(api_cls)
            print(f"  [ARTICULATION FIX] removed {label}: {prim.GetPath()}")
            return True
    except Exception as exc:
        print(f"  [ARTICULATION FIX WARN] remove {label} failed on {prim.GetPath()}: {exc}")
    return False


def _apply_api_safe(prim, api_cls, label: str):
    if not prim.IsValid():
        return False
    try:
        if not prim.HasAPI(api_cls):
            api_cls.Apply(prim)
            print(f"  [ARTICULATION FIX] applied {label}: {prim.GetPath()}")
        else:
            print(f"  [ARTICULATION FIX] already has {label}: {prim.GetPath()}")
        return True
    except Exception as exc:
        print(f"  [ARTICULATION FIX WARN] apply {label} failed on {prim.GetPath()}: {exc}")
        return False


def diagnose_robot_articulation_paths(robot_container_path: str):
    stage = omni.usd.get_context().get_stage()
    paths = [
        robot_container_path,
        f"{robot_container_path}/root_joint",
        f"{robot_container_path}/base_link",
        f"{robot_container_path}/link_1",
        f"{robot_container_path}/link_6",
    ]
    print("\n" + "=" * 60)
    print("[ARTICULATION DIAGNOSE]")
    print("=" * 60)
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        print(f"  {path}")
        print(f"    valid              = {prim.IsValid()}")
        if prim.IsValid():
            print(f"    type               = {prim.GetTypeName()}")
            print(f"    ArticulationRootAPI= {_has_api_safe(prim, UsdPhysics.ArticulationRootAPI)}")
            print(f"    RigidBodyAPI       = {_has_api_safe(prim, UsdPhysics.RigidBodyAPI)}")
            print(f"    CollisionAPI       = {_has_api_safe(prim, UsdPhysics.CollisionAPI)}")


def disable_invalid_physics_joints(robot_container_path: str):
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(robot_container_path)
    if not root.IsValid():
        print(f"  [JOINT FIX WARN] robot container not found: {robot_container_path}")
        return 0

    disabled = 0
    for prim in list(Usd.PrimRange(root)):
        type_name = str(prim.GetTypeName())
        if "Joint" not in type_name:
            continue
        try:
            joint = UsdPhysics.Joint(prim)
            body_rels = []
            try:
                body_rels.append(joint.GetBody0Rel())
            except Exception:
                pass
            try:
                body_rels.append(joint.GetBody1Rel())
            except Exception:
                pass

            invalid_targets = []
            for rel in body_rels:
                if rel is None or not rel.IsValid():
                    continue
                for target in rel.GetTargets():
                    target_prim = stage.GetPrimAtPath(target)
                    if target_prim.IsValid() and not target_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        invalid_targets.append(str(target))

            if not invalid_targets:
                continue

            try:
                attr = joint.GetJointEnabledAttr()
                if not attr or not attr.IsValid():
                    attr = joint.CreateJointEnabledAttr()
                attr.Set(False)
            except Exception:
                try:
                    attr = prim.GetAttribute("physics:jointEnabled")
                    if not attr or not attr.IsValid():
                        attr = prim.CreateAttribute("physics:jointEnabled", Sdf.ValueTypeNames.Bool)
                    attr.Set(False)
                except Exception as exc:
                    print(f"  [JOINT FIX WARN] failed to disable {prim.GetPath()}: {exc}")
                    continue

            disabled += 1
            print(f"  [JOINT FIX] disabled invalid {type_name}: {prim.GetPath()} targets={invalid_targets}")
        except Exception as exc:
            print(f"  [JOINT FIX WARN] skipped {prim.GetPath()}: {exc}")

    if disabled:
        print(f"  [JOINT FIX] disabled invalid joints: {disabled}")
    else:
        print("  [JOINT FIX] no invalid joint body targets found")
    return disabled


def _print_m0609_candidates():
    stage = omni.usd.get_context().get_stage()
    print("  [DIAG] m0609 candidate prims in current stage:")
    found = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "m0609" in path.lower():
            print(f"    - {path}  type={prim.GetTypeName()}")
            found += 1
            if found >= 80:
                print("    ... truncated ...")
                break
    if found == 0:
        print("    (none)  -> scene USD was probably not loaded correctly")


def fix_robot_articulation_root(robot_container_path: str, target_prim_path: str):
    stage = omni.usd.get_context().get_stage()
    robot_prim = stage.GetPrimAtPath(robot_container_path)
    target_prim = stage.GetPrimAtPath(target_prim_path)
    if not robot_prim.IsValid():
        _print_m0609_candidates()
        raise RuntimeError(f"Robot container not found: {robot_container_path}")
    if not target_prim.IsValid():
        _print_m0609_candidates()
        raise RuntimeError(f"Articulation root not found: {target_prim_path}")

    print("\n" + "=" * 60)
    print("[ARTICULATION FIX] root_joint -> base_link")
    print("=" * 60)
    print(f"  robot container = {robot_container_path}")
    print(f"  articulation    = {target_prim_path}")

    for prim in list(Usd.PrimRange(robot_prim)):
        if str(prim.GetPath()) == target_prim_path:
            continue
        _remove_api_safe(prim, UsdPhysics.ArticulationRootAPI, "ArticulationRootAPI")
        if PhysxSchema is not None:
            _remove_api_safe(prim, PhysxSchema.PhysxArticulationAPI, "PhysxArticulationAPI")

    _apply_api_safe(target_prim, UsdPhysics.ArticulationRootAPI, "ArticulationRootAPI")
    if PhysxSchema is not None:
        _apply_api_safe(target_prim, PhysxSchema.PhysxArticulationAPI, "PhysxArticulationAPI")

    disable_invalid_physics_joints(robot_container_path)
    diagnose_robot_articulation_paths(robot_container_path)


def disable_other_articulation_roots(target_prim_path: str):
    """Keep only the M0609 articulation root active for this control process."""
    stage = omni.usd.get_context().get_stage()
    target_path = str(target_prim_path)
    disabled = 0

    print("\n" + "=" * 60)
    print("[ARTICULATION ISOLATE] disable non-M0609 articulation roots")
    print("=" * 60)
    print(f"  keeping articulation = {target_path}")

    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path == target_path:
            continue

        has_root_api = _has_api_safe(prim, UsdPhysics.ArticulationRootAPI)
        has_physx_api = PhysxSchema is not None and _has_api_safe(prim, PhysxSchema.PhysxArticulationAPI)
        if not has_root_api and not has_physx_api:
            continue

        removed = False
        if has_root_api:
            removed = _remove_api_safe(prim, UsdPhysics.ArticulationRootAPI, "ArticulationRootAPI") or removed
        if has_physx_api:
            removed = _remove_api_safe(prim, PhysxSchema.PhysxArticulationAPI, "PhysxArticulationAPI") or removed

        if removed:
            disabled += 1
            print(f"  [ARTICULATION ISOLATE] disabled: {path}")

    if disabled:
        print(f"  [ARTICULATION ISOLATE] disabled other roots: {disabled}")
    else:
        print("  [ARTICULATION ISOLATE] no other articulation roots found")
    return disabled


def find_prim_path_by_name(root_path: str, name: str):
    stage = omni.usd.get_context().get_stage()
    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim.IsValid():
        return None
    for prim in Usd.PrimRange(root_prim):
        if prim.GetName() == name:
            return str(prim.GetPath())
    return None


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(text))[-96:] or "prim"


def _apply_physics_material(prim_path: str, material, label: str) -> bool:
    try:
        SingleGeometryPrim(
            prim_path=prim_path,
            name=f"{label}_{_safe_name(prim_path)}",
        ).apply_physics_material(material)
        return True
    except Exception as exc:
        print(f"  [SAFE GRIP WARN] material skipped: {prim_path} / {exc}")
        return False


def _xform_scale_product(prim) -> np.ndarray:
    scale = np.ones(3, dtype=float)
    try:
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() != UsdGeom.XformOp.TypeScale:
                continue
            value = op.Get()
            scale *= np.array([abs(float(value[0])), abs(float(value[1])), abs(float(value[2]))], dtype=float)
    except Exception:
        pass
    return np.maximum(scale, 1.0e-6)


def _ensure_teddy_bbox_proxy(root_path: str, material) -> str | None:
    """Create a simple invisible solid collider sized like the safe-grip teddy."""
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return None

    proxy_path = f"{root_path}/grip_bbox_collision_proxy"
    if stage.GetPrimAtPath(proxy_path).IsValid():
        stage.RemovePrim(proxy_path)

    world_size = np.array(
        [
            max(M0609_TEDDY_TARGET_WIDTH_M - 2.0 * M0609_TEDDY_PROXY_SHRINK_M, 1.0e-4),
            max(M0609_TEDDY_TARGET_WIDTH_M - 2.0 * M0609_TEDDY_PROXY_SHRINK_M, 1.0e-4),
            max(M0609_TEDDY_PROXY_HEIGHT_M - 2.0 * M0609_TEDDY_PROXY_SHRINK_M, 1.0e-4),
        ],
        dtype=float,
    )
    root_scale = _xform_scale_product(root)
    local_size = world_size / root_scale
    local_center = np.array(
        [0.0, 0.0, (M0609_TEDDY_PROXY_HEIGHT_M * 0.5) / root_scale[2]],
        dtype=float,
    )

    cube = UsdGeom.Cube.Define(stage, proxy_path)
    cube.GetSizeAttr().Set(1.0)
    proxy = cube.GetPrim()
    xform = UsdGeom.Xformable(proxy)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(float(local_center[0]), float(local_center[1]), float(local_center[2]))
    )
    xform.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(float(local_size[0]), float(local_size[1]), float(local_size[2]))
    )
    if not proxy.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI.Apply(proxy)
    UsdPhysics.CollisionAPI(proxy).CreateCollisionEnabledAttr(True)
    try:
        UsdGeom.Imageable(proxy).MakeInvisible()
    except Exception:
        pass
    _apply_physics_material(proxy_path, material, "target_proxy_material")
    print(
        f"  [SAFE GRIP] proxy={proxy_path} "
        f"world_size={_format_np(world_size)} local_size={_format_np(local_size)}"
    )
    return proxy_path


def configure_safe_grip_physics():
    if not SAFE_GRIP_PHYSICS_ENABLED:
        print("  [SAFE GRIP] physics material/proxy setup disabled")
        return

    print("\n" + "=" * 60)
    print("[SAFE GRIP] gripper/teddy physics")
    print("=" * 60)

    finger_material = PhysicsMaterial(
        prim_path="/World/Physics_Materials/m0609_finger_material",
        static_friction=FINGER_STATIC,
        dynamic_friction=FINGER_DYNAMIC,
        restitution=CONTACT_RESTITUTION,
    )
    target_material = PhysicsMaterial(
        prim_path="/World/Physics_Materials/m0609_teddy_material",
        static_friction=TARGET_STATIC,
        dynamic_friction=TARGET_DYNAMIC,
        restitution=CONTACT_RESTITUTION,
    )

    for link_name in ("left_inner_finger", "right_inner_finger"):
        link_path = find_prim_path_by_name(ROBOT_CONTAINER_PRIM_PATH, link_name)
        if not link_path:
            print(f"  [SAFE GRIP WARN] gripper link not found: {link_name}")
            continue
        if _apply_physics_material(link_path, finger_material, "finger_material"):
            print(f"  [SAFE GRIP] finger material: {link_path}")

    stage = omni.usd.get_context().get_stage()
    for root_path in M0609_TEDDY_TARGET_PRIM_PATHS:
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            print(f"  [SAFE GRIP WARN] teddy target missing: {root_path}")
            continue

        try:
            root.SetInstanceable(False)
        except Exception:
            pass

        if not root.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI.Apply(root)
        rb_api = UsdPhysics.RigidBodyAPI(root)
        rb_api.CreateRigidBodyEnabledAttr(True)
        rb_api.CreateKinematicEnabledAttr(False)
        rb_api.CreateVelocityAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        rb_api.CreateAngularVelocityAttr(Gf.Vec3f(0.0, 0.0, 0.0))

        if not root.HasAPI(UsdPhysics.MassAPI):
            UsdPhysics.MassAPI.Apply(root)
        mass_api = UsdPhysics.MassAPI(root)
        mass_api.CreateMassAttr(float(M0609_TEDDY_MASS_KG))
        local_scale = _xform_scale_product(root)
        local_com_z = (M0609_TEDDY_PROXY_HEIGHT_M * 0.5) / max(1.0e-6, float(local_scale[2]))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, float(local_com_z)))

        colliders = 0
        for child in Usd.PrimRange(root):
            if str(child.GetPath()) == root_path:
                continue
            prim_type = child.GetTypeName()
            if prim_type not in ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule"):
                continue
            if not child.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(child)
            UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(True)
            if prim_type == "Mesh":
                try:
                    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(child)
                    mesh_collision.CreateApproximationAttr().Set("convexHull")
                except Exception as exc:
                    print(f"  [SAFE GRIP WARN] MeshCollisionAPI failed: {child.GetPath()} / {exc}")
            _apply_physics_material(str(child.GetPath()), target_material, "target_material")
            colliders += 1

        proxy_path = _ensure_teddy_bbox_proxy(root_path, target_material)
        print(
            f"  [SAFE GRIP] teddy={root_path} mass={M0609_TEDDY_MASS_KG:.3f}kg "
            f"colliders={colliders} proxy={proxy_path}"
        )


def load_scene_usd():
    print("\n" + "=" * 60)
    print("[1.LOAD] integration_first.usd 로드")
    print("=" * 60)
    scene_path = Path(USD_PATH).expanduser()
    print(f"  [SCENE] requested USD = {USD_PATH}")
    if not scene_path.exists():
        print("  [SCENE ERROR] integration_first.usd file does not exist at requested path.")
        print("  [SCENE ERROR] checked default candidates:")
        for candidate in _DEFAULT_SCENE_USD_CANDIDATES:
            print(f"    - {candidate}  exists={candidate.exists()}")
        raise RuntimeError(f"Scene USD file not found: {scene_path}")

    stage = omni.usd.get_context().get_stage()
    world_prim = stage.GetPrimAtPath("/World")
    if not world_prim.IsValid():
        world_prim = UsdGeom.Xform.Define(stage, "/World").GetPrim()

    world_prim.GetReferences().AddReference(str(scene_path))
    for _ in range(30):
        simulation_app.update()

    print(f"  [OK] scene USD = {scene_path}")
    fix_robot_articulation_root(ROBOT_CONTAINER_PRIM_PATH, ARTICULATION_ROOT_PRIM_PATH)
    if DISABLE_OTHER_ARTICULATIONS:
        disable_other_articulation_roots(ARTICULATION_ROOT_PRIM_PATH)


def configure_drives():
    print("\n" + "=" * 60)
    print("[2.PHYSICS] drive 설정")
    print("=" * 60)
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(ROBOT_CONTAINER_PRIM_PATH)
    if not root.IsValid():
        raise RuntimeError(f"Robot container not found: {ROBOT_CONTAINER_PRIM_PATH}")
    count = 0
    for prim in Usd.PrimRange(root):
        for drive_type in ("angular", "linear"):
            drive = UsdPhysics.DriveAPI.Get(prim, drive_type)
            if drive:
                drive.GetStiffnessAttr().Set(DRIVE_STIFFNESS)
                drive.GetDampingAttr().Set(DRIVE_DAMPING)
                drive.GetMaxForceAttr().Set(DRIVE_MAX_FORCE)
                count += 1
    print(f"  [OK] drive updated: {count}")


def configure_gripper_open_10cm(robot):
    try:
        robot.gripper.joint_opened_positions = GRIPPER_OPEN
    except Exception:
        pass
    try:
        robot.gripper._joint_opened_positions = GRIPPER_OPEN
    except Exception:
        pass
    return GRIPPER_OPEN


def configure_gripper_close(robot, close_positions=None):
    positions = GRIPPER_CLOSE.copy() if close_positions is None else np.array(close_positions, dtype=float)
    if positions.size == 1:
        value = float(positions.reshape(-1)[0])
        positions = np.array([value, value], dtype=float)
    positions = positions.reshape(-1)[:2]
    positions = np.clip(positions, GRIPPER_CLOSE_MIN, GRIPPER_CLOSE_MAX)
    try:
        robot.gripper.joint_closed_positions = positions
    except Exception:
        pass
    try:
        robot.gripper._joint_closed_positions = positions
    except Exception:
        pass
    return positions


def open_gripper(robot, verbose=False):
    try:
        positions = configure_gripper_open_10cm(robot)
        robot.gripper.set_joint_positions(positions)
        if verbose:
            print(f"  [GRIPPER OPEN] joint={_format_np(positions)}")
    except Exception as exc:
        print(f"  [WARN] gripper open skipped: {exc}")


def force_open_gripper_for_release(robot, world, steps=0, verbose=False):
    open_gripper(robot, verbose=verbose)
    for _ in range(max(0, int(steps))):
        open_gripper(robot, verbose=False)
        world.step(render=True)


def initialize_robot(robot, world):
    robot.initialize(physics_sim_view=world.physics_sim_view)
    robot.gripper.initialize(
        physics_sim_view=world.physics_sim_view,
        articulation_apply_action_func=robot.apply_action,
        get_joint_positions_func=robot.get_joint_positions,
        set_joint_positions_func=robot.set_joint_positions,
        dof_names=robot.dof_names,
    )
    configure_gripper_open_10cm(robot)
    configure_gripper_close(robot)
    open_gripper(robot)


def register_robot(scene):
    print("\n" + "=" * 60)
    print("[3.REGISTER] M0609 등록")
    print("=" * 60)
    ee_path = find_prim_path_by_name(ROBOT_CONTAINER_PRIM_PATH, EE_LINK_NAME)
    if ee_path is None:
        raise RuntimeError(f"{EE_LINK_NAME!r} not found under {ROBOT_CONTAINER_PRIM_PATH}")
    print(f"  EE path = {ee_path}")
    for joint_name in GRIPPER_JOINTS:
        print(f"  {joint_name:<30} = {find_prim_path_by_name(ROBOT_CONTAINER_PRIM_PATH, joint_name)}")

    gripper = ParallelGripper(
        end_effector_prim_path=ee_path,
        joint_prim_names=GRIPPER_JOINTS,
        joint_opened_positions=GRIPPER_OPEN.copy(),
        joint_closed_positions=GRIPPER_CLOSE.copy(),
        action_deltas=GRIPPER_DELTA.copy(),
    )
    robot = scene.add(
        SingleManipulator(
            prim_path=MANIPULATOR_PRIM_PATH,
            name="m0609_robot",
            end_effector_prim_path=ee_path,
            gripper=gripper,
        )
    )
    print(f"  [OK] SingleManipulator prim_path={MANIPULATOR_PRIM_PATH}")
    return robot


class FileCommandInterface:
    def __init__(self):
        self.command_file = PICK_LOAD_COMMAND_FILE
        self.status_file = PICK_LOAD_STATUS_FILE
        self._last_stamp = None
        self._last_id = None
        self.command_file.parent.mkdir(parents=True, exist_ok=True)
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [FILE COMMAND] command_file={self.command_file}")
        print(f"  [FILE COMMAND] status_file ={self.status_file}")

    def publish_status(self, **payload):
        payload.setdefault("time", time.time())
        try:
            tmp = self.status_file.with_suffix(self.status_file.suffix + ".tmp")
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.status_file)
        except Exception as exc:
            print(f"  [STATUS WARN] write failed: {exc}")

    def pop_command(self):
        try:
            if not self.command_file.exists():
                return None
            stat = self.command_file.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if stamp == self._last_stamp:
                return None
            payload = json.loads(self.command_file.read_text(encoding="utf-8"))
            command_id = str(payload.get("id") or int(time.time() * 1000))
            if command_id == self._last_id:
                self._last_stamp = stamp
                return None
            self._last_stamp = stamp
            self._last_id = command_id
            mode = str(payload.get("mode") or "coord_only").strip().lower()
            frame = str(payload.get("frame") or payload.get("coord_frame") or COORD_INPUT_FRAME).strip().lower()
            if frame not in ("world", "robot_local", "base", "base_link"):
                raise RuntimeError(f"Unsupported command frame={frame!r}. Use 'world' or 'robot_local'.")
            close_positions, close_source = parse_gripper_close_from_payload(payload)
            width_status = gripper_width_status_from_payload(payload)
            is_gripper_only = mode in ("gripper_only", "set_gripper", "gripper")
            is_arm_joint_mode = mode in ARM_JOINT_COMMAND_MODES or mode in ARM_JOINT_QUERY_MODES
            is_pick_close_only = mode in PICK_CLOSE_ONLY_MODES
            if is_gripper_only or is_arm_joint_mode:
                start = None
                end = None
            elif is_pick_close_only:
                start = _parse_vec3(
                    payload.get("start")
                    or payload.get("pick")
                    or payload.get("pick_position")
                    or payload.get("start_position"),
                    "pick_position",
                )
                end = start.copy()
            else:
                start = _parse_vec3(payload.get("start") or payload.get("pick") or payload.get("start_position"), "start")
                end = _parse_vec3(payload.get("end") or payload.get("goal") or payload.get("place") or payload.get("goal_position"), "end")
            print(
                f"  [FILE COMMAND] received id={command_id}, mode={mode}, frame={frame}, "
                f"start={_format_np(start) if start is not None else None}, "
                f"end={_format_np(end) if end is not None else None}, "
                f"gripper_close={_format_np(close_positions)} ({close_source})"
            )
            if width_status:
                print(
                    "  [GRIPPER WIDTH] requested="
                    f"{width_status['requested_gripper_width_m'] * 1000.0:.1f}mm, "
                    f"effective={width_status['effective_gripper_width_m'] * 1000.0:.1f}mm, "
                    f"margin={width_status['gripper_contact_margin_m'] * 1000.0:.1f}mm"
                )
            return {
                "id": command_id,
                "mode": mode,
                "frame": frame,
                "start": start,
                "end": end,
                "gripper_close": close_positions,
                "gripper_close_source": close_source,
                "gripper_width_status": width_status,
                "raw": payload,
            }
        except Exception as exc:
            print(f"  [FILE COMMAND WARN] failed to read command: {exc}")
            self._last_stamp = None
            return None


def coordinate_to_pick_drop(start, end, frame: str | None = None):
    """Convert incoming command coordinates into controller WORLD coordinates.

    In the normal path, frame='world':
        start/end are USD stage world coordinates and are passed through unchanged
        except optional Z offsets.

    frame='robot_local' is kept only for compatibility/debug. In that case inputs
    are transformed from ARTICULATION_ROOT_PRIM_PATH local coordinates to world
    coordinates before being passed to the controller.
    """
    frame = (frame or COORD_INPUT_FRAME).strip().lower()
    pick_input = np.array(start, dtype=float).copy()
    drop_input = np.array(end, dtype=float).copy()

    if frame in ("world", ""):
        pick_world = pick_input.copy()
        drop_world = drop_input.copy()
        print("  [COORD FRAME] WORLD passthrough enabled: no robot-local transform is applied")
    elif frame in ("robot_local", "base", "base_link"):
        pick_world = robot_local_to_world_xyz(pick_input)
        drop_world = robot_local_to_world_xyz(drop_input)
        print("  [COORD FRAME] robot-local input converted to WORLD controller targets")
    else:
        raise RuntimeError(f"Unsupported coordinate frame: {frame!r}")

    if COORD_INPUT_IS_BOTTOM:
        lift_to_center = COORD_OBJECT_HEIGHT_M * 0.5
        pick_world[2] += lift_to_center
        drop_world[2] += lift_to_center + COORD_DROP_RELEASE_HEIGHT_M

    pick_world[2] += COORD_PICK_Z_OFFSET_M
    drop_world[2] += COORD_DROP_Z_OFFSET_M
    return pick_world, drop_world


def main():
    my_world = None
    try:
        my_world = World(stage_units_in_meters=1.0)
        load_scene_usd()
        configure_drives()
        robot = register_robot(my_world.scene)

        print("\n" + "=" * 60)
        print("[4.RESET/INIT]")
        print("=" * 60)
        my_world.reset()
        initialize_robot(robot, my_world)
        for _ in range(30):
            my_world.step(render=True)
        configure_safe_grip_physics()
        for _ in range(5):
            my_world.step(render=True)

        controller = PickPlaceController(
            name="m0609_coord_only_pick_place_controller",
            gripper=robot.gripper,
            robot_articulation=robot,
            end_effector_initial_height=END_EFFECTOR_INITIAL_HEIGHT,
            events_dt=EVENTS_DT,
            urdf_path=M0609_URDF_PATH,
            robot_description_path=M0609_DESCRIPTION_PATH,
            rmpflow_config_path=M0609_RMPFLOW_CONFIG_PATH,
            end_effector_frame_name=EE_LINK_NAME,
        )
        print("  [OK] PickPlaceController created")
        if SYNC_MOTION_POLICY_BASE_TO_WORLD:
            sync_motion_policy_base_to_world(controller, verbose=SYNC_MOTION_POLICY_DEBUG)

        command_interface = FileCommandInterface()
        ee_pos, _ = robot.end_effector.get_world_pose()
        print("\n" + "=" * 60)
        print("[READY] coordinate-only pick/load")
        print("=" * 60)
        print(f"  scene USD        = {USD_PATH}")
        print(f"  robot container  = {ROBOT_CONTAINER_PRIM_PATH}")
        print(f"  manipulator prim = {MANIPULATOR_PRIM_PATH}")
        print(f"  EE initial       = {_format_np(ee_pos)}")
        print(f"  EE offset        = {_format_np(EE_OFFSET)}")
        print(f"  closed joint     = {_format_np(GRIPPER_CLOSE)}")
        print(f"  target width     = {M0609_TARGET_OBJECT_WIDTH_M * 1000.0:.1f} mm")
        print(f"  gripper margin   = {GRIPPER_CONTACT_MARGIN_M * 1000.0:.1f} mm")
        print(f"  target friction  = static {TARGET_STATIC:.2f}, dynamic {TARGET_DYNAMIC:.2f}")
        print(f"  finger friction  = static {FINGER_STATIC:.2f}, dynamic {FINGER_DYNAMIC:.2f}")
        print(f"  teddy mass       = {M0609_TEDDY_MASS_KG:.3f} kg")
        try:
            arm_status = get_arm_joint_status(robot)
            print(f"  arm joint names  = {arm_status['arm_joint_names']}")
            print(f"  arm joints deg   = {_format_np(arm_status['arm_joints_deg'])}")
        except Exception as exc:
            print(f"  arm joints       = unavailable ({exc})")
        print(f"  coord frame      = {COORD_INPUT_FRAME}  # default: world passthrough")
        print(f"  motion policy base sync = {SYNC_MOTION_POLICY_BASE_TO_WORLD}")
        print(f"  sync every step  = {SYNC_MOTION_POLICY_BASE_EVERY_STEP}")
        print(f"  input is bottom  = {COORD_INPUT_IS_BOTTOM}")
        try:
            base_world = get_prim_world_xyz(ARTICULATION_ROOT_PRIM_PATH)
            print(f"  base_link world  = {_format_np(base_world)}")
        except Exception as exc:
            print(f"  base_link world  = unavailable ({exc})")
        print("  command JSON     = {'mode':'coord_only','frame':'world','start':[x,y,z],'end':[x,y,z]} | {'mode':'joint_control','arm_joints_deg':[0,-20,35,0,45,0]} | {'mode':'joint_control','joint_index':3,'joint_deg':45}")
        print("  controller/RMPFlow base pose is synced to base_link WORLD pose before motion")

        if PICK_LOAD_AUTO_PLAY:
            try:
                my_world.play()
                print("  [AUTO PLAY] world.play()")
            except Exception as exc:
                print(f"  [WARN] world.play failed: {exc}")

        active = False
        active_mode = None
        active_cmd = None
        picking_position = None
        placing_position = None
        pick_settle_started_at = None
        pick_settle_done = False
        grip_hold_started_at = None
        grip_hold_done = False
        last_debug_log_time = 0.0
        last_status_time = 0.0
        manual_status_hold_until = 0.0

        if PICK_LOAD_WAIT_FOR_COMMAND:
            command_interface.publish_status(state="waiting_command", message="waiting for coord_only start/end command")

        while simulation_app.is_running():
            my_world.step(render=True)

            incoming = command_interface.pop_command()
            if incoming is not None:
                mode = str(incoming.get("mode", "coord_only")).strip().lower()
                gripper_close_positions = incoming.get("gripper_close", GRIPPER_CLOSE.copy())
                if mode in ARM_JOINT_QUERY_MODES:
                    print("\n" + "=" * 60)
                    print("[ARM JOINT QUERY] current M0609 joint values")
                    print("=" * 60)
                    status = get_arm_joint_status(robot)
                    print(f"  arm names       = {status['arm_joint_names']}")
                    print(f"  arm joints deg  = {_format_np(status['arm_joints_deg'])}")
                    print(f"  arm joints rad  = {_format_np(status['arm_joints_rad'])}")
                    command_interface.publish_status(
                        state="joint_status",
                        id=incoming["id"],
                        mode=mode,
                        **status,
                    )
                    continue

                if mode in ARM_JOINT_COMMAND_MODES:
                    print("\n" + "=" * 60)
                    print("[ARM JOINT COMMAND] apply M0609 joint 1~6 values")
                    print("=" * 60)
                    print(f"  raw payload = {incoming.get('raw', {})}")
                    try:
                        result = apply_arm_joint_command(robot, my_world, incoming.get("raw", {}))
                        print(f"  selected joints = {result['selected_arm_joints']}")
                        print(f"  arm names       = {result['arm_joint_names']}")
                        print(f"  target deg      = {_format_np(result['target_arm_joints_deg'])}")
                        print(f"  current deg     = {_format_np(result['current_arm_joints_deg'])}")
                        command_interface.publish_status(
                            state="joint_done",
                            id=incoming["id"],
                            **result,
                        )
                    except Exception as exc:
                        print(f"  [ARM JOINT ERROR] {exc}")
                        traceback.print_exc()
                        command_interface.publish_status(
                            state="joint_error",
                            id=incoming["id"],
                            mode=mode,
                            error=str(exc),
                        )
                    manual_status_hold_until = time.time() + MANUAL_STATUS_HOLD_SEC
                    continue

                if mode in ("gripper_only", "set_gripper", "gripper"):
                    print("\n" + "=" * 60)
                    print("[GRIPPER COMMAND] apply gripper link/joint values")
                    print("=" * 60)
                    raw_payload = incoming.get("raw", {})
                    hold_steps = max(
                        1,
                        int(
                            raw_payload.get("gripper_hold_steps")
                            or raw_payload.get("hold_steps")
                            or GRIPPER_COMMAND_HOLD_STEPS
                        ),
                    )
                    print(
                        f"  gripper close = {_format_np(gripper_close_positions)} "
                        f"source={incoming.get('gripper_close_source', 'default')} "
                        f"hold_steps={hold_steps}"
                    )
                    try:
                        gripper_status = apply_gripper_joint_command(
                            robot,
                            my_world,
                            gripper_close_positions,
                            hold_steps,
                        )
                        print(
                            "  gripper actual = "
                            f"{_format_np(gripper_status['current_gripper_joints_rad'])} "
                            f"names={gripper_status['gripper_joint_names']}"
                        )
                        status_payload = {
                            "state": "gripper_done",
                            "id": incoming["id"],
                            "mode": mode,
                            "gripper_close": np.array(gripper_close_positions, dtype=float).tolist(),
                            "gripper_close_source": incoming.get("gripper_close_source", "default"),
                            "gripper_hold_steps": hold_steps,
                            "message": "gripper width command applied",
                            **incoming.get("gripper_width_status", {}),
                            **gripper_status,
                        }
                        for key in (
                            "gripper_width_mm",
                            "gripper_gap_mm",
                            "gripper_opening_mm",
                            "gripper_width_m",
                            "gripper_gap_m",
                            "gripper_opening_m",
                        ):
                            if key in raw_payload:
                                status_payload[key] = raw_payload[key]
                        command_interface.publish_status(**status_payload)
                    except Exception as exc:
                        print(f"  [GRIPPER ERROR] {exc}")
                        traceback.print_exc()
                        command_interface.publish_status(
                            state="gripper_error",
                            id=incoming["id"],
                            mode=mode,
                            error=str(exc),
                            gripper_close=np.array(gripper_close_positions, dtype=float).tolist(),
                            gripper_close_source=incoming.get("gripper_close_source", "default"),
                            **incoming.get("gripper_width_status", {}),
                        )
                    manual_status_hold_until = time.time() + MANUAL_STATUS_HOLD_SEC
                    continue

                active_cmd = incoming
                active_mode = "pick_close_only" if mode in PICK_CLOSE_ONLY_MODES else "coord_only"
                manual_status_hold_until = 0.0
                picking_position, placing_position = coordinate_to_pick_drop(
                    incoming["start"], incoming["end"], frame=incoming.get("frame", COORD_INPUT_FRAME)
                )
                print("\n" + "=" * 60)
                print("[COORD COMMAND] WORLD target start")
                print("=" * 60)
                print(f"  command frame      = {incoming.get('frame', COORD_INPUT_FRAME)}")
                print(f"  raw start          = {_format_np(incoming['start'])}")
                print(f"  raw end            = {_format_np(incoming['end'])}")
                print(f"  controller pick WORLD = {_format_np(picking_position)}")
                print(f"  controller drop WORLD = {_format_np(placing_position)}")
                try:
                    print(f"  pick in robot local   = {_format_np(world_to_robot_local_xyz(picking_position))}  # debug only")
                    print(f"  drop in robot local   = {_format_np(world_to_robot_local_xyz(placing_position))}  # debug only")
                except Exception as exc:
                    print(f"  robot-local debug     = unavailable ({exc})")
                ee_now, _ = robot.end_effector.get_world_pose()
                gripper_close_positions = incoming.get("gripper_close", GRIPPER_CLOSE.copy())
                print(f"  current EE WORLD      = {_format_np(ee_now)}")
                print(
                    f"  gripper close         = {_format_np(gripper_close_positions)} "
                    f"source={incoming.get('gripper_close_source', 'default')}"
                )
                controller.reset()
                if SYNC_MOTION_POLICY_BASE_TO_WORLD:
                    sync_motion_policy_base_to_world(controller, verbose=SYNC_MOTION_POLICY_DEBUG)
                configure_gripper_close(robot, gripper_close_positions)
                open_gripper(robot)
                for _ in range(15):
                    my_world.step(render=True)
                active = True
                pick_settle_started_at = None
                pick_settle_done = False
                grip_hold_started_at = None
                grip_hold_done = False
                last_debug_log_time = 0.0
                command_interface.publish_status(
                    state="running",
                    id=incoming["id"],
                    mode=active_mode,
                    frame=incoming.get("frame", COORD_INPUT_FRAME),
                    start=incoming["start"].tolist(),
                    end=incoming["end"].tolist(),
                    pick_position_world=picking_position.tolist(),
                    drop_position_world=placing_position.tolist(),
                    gripper_close=incoming.get("gripper_close", GRIPPER_CLOSE.copy()).tolist(),
                    gripper_close_source=incoming.get("gripper_close_source", "default"),
                    **incoming.get("gripper_width_status", {}),
                )

            if not my_world.is_playing():
                now = time.time()
                if now - last_status_time > 1.0:
                    print("  [WAIT] Isaac Sim world is not playing. Press Play or use PICK_LOAD_AUTO_PLAY=1.")
                    last_status_time = now
                continue

            if not active:
                now = time.time()
                if now < manual_status_hold_until:
                    continue
                if now - last_status_time > 2.0:
                    command_interface.publish_status(state="waiting_command", message="waiting for coord_only start/end command")
                    last_status_time = now
                continue

            event = controller.get_current_event()
            current_joints = _read_robot_joint_positions(
                robot,
                world=my_world,
                retries=1,
                label="coord controller step",
            )

            if SEPARATE_DESCENT_AND_GRIP and event == 2 and not pick_settle_done:
                if pick_settle_started_at is None:
                    pick_settle_started_at = time.time()
                    print(f"  [SETTLE BEFORE GRIP] waiting before close; pick={_format_np(picking_position)}")

                elapsed = time.time() - pick_settle_started_at
                ee_pos, _ = robot.end_effector.get_world_pose()
                expected_ee = picking_position + EE_OFFSET
                xy_err = float(np.linalg.norm(np.asarray(ee_pos[:2]) - expected_ee[:2]))
                z_err = float(abs(float(ee_pos[2]) - float(expected_ee[2])))
                near_pick = xy_err <= PICK_SETTLE_XY_TOL_M and z_err <= PICK_SETTLE_Z_TOL_M
                ready = (elapsed >= PICK_SETTLE_HOLD_SEC and near_pick) or elapsed >= PICK_SETTLE_MAX_WAIT_SEC

                if not ready:
                    open_gripper(robot)
                    now = time.time()
                    if now - last_debug_log_time > 0.35:
                        print(
                            f"  [SETTLE BEFORE GRIP] elapsed={elapsed:.2f}s, "
                            f"xy_err={xy_err*1000.0:.1f}mm, z_err={z_err*1000.0:.1f}mm, "
                            f"ee={_format_np(ee_pos)}, expected={_format_np(expected_ee)}"
                        )
                        last_debug_log_time = now
                    continue

                pick_settle_done = True
                print(f"  [SETTLE DONE] close starts: elapsed={elapsed:.2f}s, xy_err={xy_err*1000.0:.1f}mm, z_err={z_err*1000.0:.1f}mm")

            if SEPARATE_DESCENT_AND_GRIP and event == 4 and not grip_hold_done:
                if grip_hold_started_at is None:
                    grip_hold_started_at = time.time()
                    print("  [GRIP HOLD] hold closed before lift")
                elapsed = time.time() - grip_hold_started_at
                if elapsed < GRIP_SETTLE_HOLD_SEC:
                    now = time.time()
                    if now - last_debug_log_time > 0.35:
                        print(f"  [GRIP HOLD] remaining={max(0.0, GRIP_SETTLE_HOLD_SEC - elapsed):.2f}s")
                        last_debug_log_time = now
                    continue
                grip_hold_done = True
                print("  [GRIP HOLD DONE] lift starts")

            if active_mode == "pick_close_only" and event >= 4 and (
                grip_hold_done or not SEPARATE_DESCENT_AND_GRIP
            ):
                ee_pos, _ = robot.end_effector.get_world_pose()
                gripper_status = get_gripper_joint_status(
                    robot,
                    world=my_world,
                    target_positions=gripper_close_positions,
                )
                print("\n[PICK CLOSE DONE] pick position reached and gripper closed.")
                command_interface.publish_status(
                    state="pick_close_done",
                    id=None if active_cmd is None else active_cmd["id"],
                    mode=active_mode,
                    frame=None if active_cmd is None else active_cmd.get("frame", COORD_INPUT_FRAME),
                    pick_position_world=picking_position.tolist(),
                    end_effector_world=np.asarray(ee_pos, dtype=float).tolist(),
                    gripper_close=np.asarray(gripper_close_positions, dtype=float).tolist(),
                    gripper_close_source=None if active_cmd is None else active_cmd.get("gripper_close_source", "default"),
                    current_event=event,
                    message="pick position reached and gripper closed",
                    **(active_cmd.get("gripper_width_status", {}) if active_cmd is not None else {}),
                    **gripper_status,
                )
                active = False
                active_mode = None
                active_cmd = None
                picking_position = None
                placing_position = None
                manual_status_hold_until = time.time() + MANUAL_STATUS_HOLD_SEC
                continue

            if SYNC_MOTION_POLICY_BASE_TO_WORLD and SYNC_MOTION_POLICY_BASE_EVERY_STEP:
                sync_motion_policy_base_to_world(controller, verbose=False)

            actions = controller.forward(
                picking_position=picking_position,
                placing_position=placing_position,
                current_joint_positions=current_joints,
                end_effector_offset=EE_OFFSET,
            )
            robot.apply_action(actions)

            if RELEASE_FORCE_OPEN_GRIPPER and event >= RELEASE_OPEN_EVENT:
                open_gripper(robot)

            now = time.time()
            if now - last_debug_log_time > 0.25:
                ee_pos, _ = robot.end_effector.get_world_pose()
                print(
                    f"  [COORD RUN event={event}] "
                    f"pick_WORLD={_format_np(picking_position)} drop_WORLD={_format_np(placing_position)} "
                    f"ee_WORLD={_format_np(ee_pos)}"
                )
                last_debug_log_time = now

            if controller.is_done():
                print("\n[COORD DONE] controller finished. Opening gripper and settling.")
                if RELEASE_FORCE_OPEN_GRIPPER:
                    force_open_gripper_for_release(robot, my_world, steps=RELEASE_OPEN_HOLD_STEPS, verbose=True)
                for _ in range(POST_DROP_SETTLE_STEPS):
                    if RELEASE_FORCE_OPEN_GRIPPER:
                        open_gripper(robot)
                    my_world.step(render=True)
                command_interface.publish_status(
                    state="done",
                    id=None if active_cmd is None else active_cmd["id"],
                    mode=active_mode or "coord_only",
                    frame=None if active_cmd is None else active_cmd.get("frame", COORD_INPUT_FRAME),
                    pick_position_world=picking_position.tolist(),
                    drop_position_world=placing_position.tolist(),
                    message="coordinate-only pick/drop motion completed",
                )
                active = False
                active_mode = None
                active_cmd = None
                picking_position = None
                placing_position = None
                controller.reset()
                open_gripper(robot)

    except Exception as exc:
        print("\n[FATAL] coordinate-only script failed")
        print(f"  error: {exc}")
        traceback.print_exc()
        try:
            if my_world is not None:
                my_world.pause()
        except Exception:
            pass
    finally:
        print("시뮬레이션 종료")
        simulation_app.close()


if __name__ == "__main__":
    main()
