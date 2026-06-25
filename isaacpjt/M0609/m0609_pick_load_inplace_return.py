# m0609_pick_load_inplace.py
#
# Isaac Sim 5.1 Script Editor에서 실행하는 현재 Stage 접속형 Pick & Place 제어기입니다.
#
# 실행 조건:
#   1) integration_first.usd가 현재 Isaac Sim에 열려 있어야 합니다.
#   2) 이 스크립트는 Nav2 주행 전에 한 번만 실행합니다.
#   3) 외부 터미널에서는 m0609_pick_load_ros_file_bridge.py를 실행합니다.
#
# 동작:
#   /tmp/m0609_pick_load_command.json 감시
#   -> M0609 PickPlaceController 실행
#   -> /tmp/m0609_pick_load_status.json에 waiting/running/done/error 기록
#
# 주의:
#   - 현재 세션에서 이 스크립트를 여러 번 실행하지 마세요.
#   - 처음 실행 시 기존 Stage를 다시 불러오지는 않지만 World reset을 한 번 수행합니다.
#     따라서 반드시 Nav2 주행 전에 실행하세요.

import asyncio
import builtins
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

try:
    from pxr import PhysxSchema
except Exception:
    PhysxSchema = None

from isaacsim.core.api import World
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator


# =============================================================================
# 프로젝트 경로
# =============================================================================

PROJECT_DIR = Path.home() / "cobot3_ws/isaacpjt/M0609"
RMPFLOW_DIR = PROJECT_DIR / "rmpflow"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

if str(RMPFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(RMPFLOW_DIR))

from m0609_pick_place_controller import PickPlaceController


# =============================================================================
# 현재 통합 Stage의 M0609 경로
# =============================================================================

ROBOT_CONTAINER_PRIM_PATH = (
    "/World/warehouse_prj2/assemble_finish/"
    "m0609_camera/m0609"
)

# 기존 독립 실행형 코드와 동일하게, 실행 전에 ArticulationRootAPI를
# root_joint에서 base_link로 옮긴 뒤 이 경로로 제어합니다.
ARTICULATION_ROOT_PRIM_PATH = (
    ROBOT_CONTAINER_PRIM_PATH + "/base_link"
)

MANIPULATOR_PRIM_PATH = ARTICULATION_ROOT_PRIM_PATH
MOTION_POLICY_BASE_PRIM_PATH = ARTICULATION_ROOT_PRIM_PATH

EE_LINK_NAME = "link_6"

# ParallelGripper가 직접 제어할 두 구동 관절 이름
GRIPPER_JOINTS = [
    "finger_joint",
    "right_inner_knuckle_joint",
]


# =============================================================================
# M0609 RMPFlow 설정 파일
# =============================================================================

M0609_URDF_PATH = str(
    PROJECT_DIR / "doosan-robot2/urdf/m0609_isaac_sim.urdf"
)

M0609_DESCRIPTION_PATH = str(
    PROJECT_DIR / "rmpflow/m0609_description.yaml"
)

M0609_RMPFLOW_CONFIG_PATH = str(
    PROJECT_DIR / "rmpflow/m0609_rmpflow_common.yaml"
)


# =============================================================================
# 명령·상태 파일
# =============================================================================

PICK_LOAD_COMMAND_FILE = Path(
    "/tmp/m0609_pick_load_command.json"
)

PICK_LOAD_STATUS_FILE = Path(
    "/tmp/m0609_pick_load_status.json"
)


# =============================================================================
# Drive / Gripper / Controller 설정
# =============================================================================

DRIVE_STIFFNESS = 1.0e8
DRIVE_DAMPING = 1.0e4
DRIVE_MAX_FORCE = 1.0e8

GRIPPER_OPEN = np.array(
    [0.0, 0.0],
    dtype=float,
)

GRIPPER_CLOSE_DEFAULT = np.array(
    [0.42, 0.42],
    dtype=float,
)

GRIPPER_DELTA = np.array(
    [-0.5, -0.5],
    dtype=float,
)

GRIPPER_OPEN_WIDTH_M = 0.10
GRIPPER_CLOSE_AT_ZERO_WIDTH = 0.50
GRIPPER_CLOSE_MIN = 0.00
GRIPPER_CLOSE_MAX = 0.50

EE_OFFSET = np.array(
    [0.0, 0.0, 0.22],
    dtype=float,
)

END_EFFECTOR_INITIAL_HEIGHT = 1.10

EVENTS_DT = [
    0.006,
    0.002,
    0.012,
    0.06,
    0.002,
    0.004,
    0.0015,
    1.0,
    0.006,
    0.06,
]

SYNC_MOTION_POLICY_BASE_EVERY_STEP = True

SEPARATE_DESCENT_AND_GRIP = True

PICK_SETTLE_HOLD_SEC = 0.35
PICK_SETTLE_MAX_WAIT_SEC = 2.0
PICK_SETTLE_XY_TOL_M = 0.035
PICK_SETTLE_Z_TOL_M = 0.045

GRIP_SETTLE_HOLD_SEC = 0.45

RELEASE_OPEN_EVENT = 7
RELEASE_OPEN_HOLD_STEPS = 60
POST_DROP_SETTLE_STEPS = 45

# Pick & Place가 끝난 뒤 작업 시작 전 M0609 관절 자세로 복귀
ARM_JOINT_NAMES = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
]

RETURN_MAX_STEP_RAD = 0.010
RETURN_TOLERANCE_RAD = 0.010
RETURN_HOLD_STEPS = 20
RETURN_TIMEOUT_SEC = 25.0


# =============================================================================
# 공통 유틸리티
# =============================================================================

def format_np(value, precision=4):
    return np.array2string(
        np.asarray(value, dtype=float),
        precision=precision,
        suppress_small=True,
    )


def parse_vec3(value, label):
    arr = np.asarray(value, dtype=float).reshape(-1)

    if arr.size != 3:
        raise RuntimeError(
            f"{label} must contain exactly 3 values: {value!r}"
        )

    if not np.all(np.isfinite(arr)):
        raise RuntimeError(
            f"{label} contains a non-finite value: {value!r}"
        )

    return arr


def gripper_width_to_close_joint(width_m):
    width = float(width_m)

    if not np.isfinite(width):
        raise RuntimeError(
            f"gripper_width_m must be finite: {width_m!r}"
        )

    width = float(
        np.clip(
            width,
            0.0,
            GRIPPER_OPEN_WIDTH_M,
        )
    )

    ratio_closed = (
        1.0
        - width / max(1.0e-6, GRIPPER_OPEN_WIDTH_M)
    )

    value = (
        ratio_closed
        * GRIPPER_CLOSE_AT_ZERO_WIDTH
    )

    return float(
        np.clip(
            value,
            GRIPPER_CLOSE_MIN,
            GRIPPER_CLOSE_MAX,
        )
    )


def parse_gripper_close(payload):
    if payload.get("gripper_close_joint") is not None:
        value = float(payload["gripper_close_joint"])
        value = float(
            np.clip(
                value,
                GRIPPER_CLOSE_MIN,
                GRIPPER_CLOSE_MAX,
            )
        )

        return (
            np.array([value, value], dtype=float),
            "gripper_close_joint",
        )

    if payload.get("gripper_width_m") is not None:
        value = gripper_width_to_close_joint(
            payload["gripper_width_m"]
        )

        return (
            np.array([value, value], dtype=float),
            "gripper_width_m",
        )

    if payload.get("gripper_width_mm") is not None:
        value = gripper_width_to_close_joint(
            float(payload["gripper_width_mm"]) / 1000.0
        )

        return (
            np.array([value, value], dtype=float),
            "gripper_width_mm",
        )

    return (
        GRIPPER_CLOSE_DEFAULT.copy(),
        "default",
    )


def get_prim_world_matrix(prim_path):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)

    if not prim.IsValid():
        raise RuntimeError(
            f"Prim not found: {prim_path}"
        )

    cache = UsdGeom.XformCache(
        Usd.TimeCode.Default()
    )

    return cache.GetLocalToWorldTransform(prim)


def get_prim_world_pose_wxyz(prim_path):
    matrix = get_prim_world_matrix(prim_path)

    position = np.asarray(
        matrix.ExtractTranslation(),
        dtype=float,
    )

    quaternion = matrix.ExtractRotationQuat()
    imaginary = quaternion.GetImaginary()

    orientation_wxyz = np.array(
        [
            quaternion.GetReal(),
            imaginary[0],
            imaginary[1],
            imaginary[2],
        ],
        dtype=float,
    )

    return position, orientation_wxyz


def robot_local_to_world_xyz(local_xyz):
    matrix = get_prim_world_matrix(
        MOTION_POLICY_BASE_PRIM_PATH
    )

    point = Gf.Vec3d(
        float(local_xyz[0]),
        float(local_xyz[1]),
        float(local_xyz[2]),
    )

    return np.asarray(
        matrix.Transform(point),
        dtype=float,
    )


def world_to_robot_local_xyz(world_xyz):
    matrix = get_prim_world_matrix(
        MOTION_POLICY_BASE_PRIM_PATH
    ).GetInverse()

    point = Gf.Vec3d(
        float(world_xyz[0]),
        float(world_xyz[1]),
        float(world_xyz[2]),
    )

    return np.asarray(
        matrix.Transform(point),
        dtype=float,
    )


def find_prim_path_by_name(root_path, prim_name):
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)

    if not root.IsValid():
        return None

    for prim in Usd.PrimRange(root):
        if prim.GetName() == prim_name:
            return str(prim.GetPath())

    return None


# =============================================================================
# Articulation Root 및 Drive 설정
# =============================================================================

def remove_api_safe(prim, api_type):
    try:
        if prim.IsValid() and prim.HasAPI(api_type):
            prim.RemoveAPI(api_type)
    except Exception as exc:
        print(
            "[WARN] API remove failed:",
            prim.GetPath(),
            exc,
        )


def apply_api_safe(prim, api_type):
    try:
        if prim.IsValid() and not prim.HasAPI(api_type):
            api_type.Apply(prim)
    except Exception as exc:
        print(
            "[WARN] API apply failed:",
            prim.GetPath(),
            exc,
        )


def fix_articulation_root_to_base_link():
    stage = omni.usd.get_context().get_stage()

    robot_root = stage.GetPrimAtPath(
        ROBOT_CONTAINER_PRIM_PATH
    )

    base_link = stage.GetPrimAtPath(
        ARTICULATION_ROOT_PRIM_PATH
    )

    if not robot_root.IsValid():
        raise RuntimeError(
            "M0609 container Prim does not exist: "
            f"{ROBOT_CONTAINER_PRIM_PATH}"
        )

    if not base_link.IsValid():
        raise RuntimeError(
            "M0609 base_link Prim does not exist: "
            f"{ARTICULATION_ROOT_PRIM_PATH}"
        )

    print("\n[ARTICULATION ROOT]")
    print(
        "Move ArticulationRootAPI to:",
        ARTICULATION_ROOT_PRIM_PATH,
    )

    for prim in Usd.PrimRange(robot_root):
        if str(prim.GetPath()) == ARTICULATION_ROOT_PRIM_PATH:
            continue

        remove_api_safe(
            prim,
            UsdPhysics.ArticulationRootAPI,
        )

        if PhysxSchema is not None:
            remove_api_safe(
                prim,
                PhysxSchema.PhysxArticulationAPI,
            )

    apply_api_safe(
        base_link,
        UsdPhysics.ArticulationRootAPI,
    )

    if PhysxSchema is not None:
        apply_api_safe(
            base_link,
            PhysxSchema.PhysxArticulationAPI,
        )


def configure_drives():
    stage = omni.usd.get_context().get_stage()
    robot_root = stage.GetPrimAtPath(
        ROBOT_CONTAINER_PRIM_PATH
    )

    if not robot_root.IsValid():
        raise RuntimeError(
            f"Robot not found: {ROBOT_CONTAINER_PRIM_PATH}"
        )

    count = 0

    for prim in Usd.PrimRange(robot_root):
        for drive_type in ("angular", "linear"):
            drive = UsdPhysics.DriveAPI.Get(
                prim,
                drive_type,
            )

            if not drive:
                continue

            drive.GetStiffnessAttr().Set(
                DRIVE_STIFFNESS
            )

            drive.GetDampingAttr().Set(
                DRIVE_DAMPING
            )

            drive.GetMaxForceAttr().Set(
                DRIVE_MAX_FORCE
            )

            count += 1

    print(
        f"[DRIVE] updated drive count: {count}"
    )


# =============================================================================
# Gripper
# =============================================================================

def configure_gripper_close(
    robot,
    close_positions,
):
    positions = np.asarray(
        close_positions,
        dtype=float,
    ).reshape(-1)

    if positions.size == 1:
        positions = np.repeat(
            positions,
            2,
        )

    positions = positions[:2]

    positions = np.clip(
        positions,
        GRIPPER_CLOSE_MIN,
        GRIPPER_CLOSE_MAX,
    )

    try:
        robot.gripper.joint_closed_positions = positions
    except Exception:
        pass

    try:
        robot.gripper._joint_closed_positions = positions
    except Exception:
        pass

    return positions


def configure_gripper_open(robot):
    try:
        robot.gripper.joint_opened_positions = (
            GRIPPER_OPEN.copy()
        )
    except Exception:
        pass

    try:
        robot.gripper._joint_opened_positions = (
            GRIPPER_OPEN.copy()
        )
    except Exception:
        pass


def open_gripper(robot):
    configure_gripper_open(robot)

    robot.gripper.set_joint_positions(
        GRIPPER_OPEN.copy()
    )


# =============================================================================
# RMPFlow base pose 동기화
# =============================================================================

def sync_motion_policy_base_to_world(
    controller,
    verbose=False,
):
    base_position, base_orientation = (
        get_prim_world_pose_wxyz(
            MOTION_POLICY_BASE_PRIM_PATH
        )
    )

    child_names = (
        "_cspace_controller",
        "cspace_controller",
        "_motion_policy_controller",
        "motion_policy_controller",
        "_articulation_motion_policy",
        "articulation_motion_policy",
        "_motion_policy",
        "motion_policy",
        "_rmpflow",
        "rmpflow",
        "_policy",
        "policy",
        "_controller",
        "controller",
    )

    queue = [
        ("controller", controller)
    ]

    visited = set()
    synchronized = []

    while queue:
        object_name, obj = queue.pop(0)

        if obj is None:
            continue

        if id(obj) in visited:
            continue

        visited.add(id(obj))

        try:
            setter = getattr(
                obj,
                "set_robot_base_pose",
            )
        except Exception:
            setter = None

        if callable(setter):
            try:
                setter(
                    robot_position=base_position,
                    robot_orientation=base_orientation,
                )

                synchronized.append(
                    object_name
                )

            except TypeError:
                try:
                    setter(
                        base_position,
                        base_orientation,
                    )

                    synchronized.append(
                        object_name
                    )

                except Exception:
                    pass

            except Exception:
                pass

        for child_name in child_names:
            try:
                child = getattr(
                    obj,
                    child_name,
                )
            except Exception:
                child = None

            if (
                child is not None
                and id(child) not in visited
            ):
                queue.append(
                    (
                        f"{object_name}.{child_name}",
                        child,
                    )
                )

    if verbose:
        print(
            "[RMPFLOW BASE] world position:",
            format_np(base_position),
        )

        print(
            "[RMPFLOW BASE] synchronized:",
            synchronized,
        )


# =============================================================================
# Command / Status 파일
# =============================================================================

class FileCommandInterface:
    def __init__(self):
        self.command_file = PICK_LOAD_COMMAND_FILE
        self.status_file = PICK_LOAD_STATUS_FILE

        self.command_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.status_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.last_stamp = None
        self.last_id = None

    def publish_status(self, **payload):
        payload.setdefault(
            "time",
            time.time(),
        )

        temporary = self.status_file.with_name(
            f".{self.status_file.name}."
            f"{os.getpid()}."
            f"{time.time_ns()}.tmp"
        )

        try:
            temporary.write_text(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            os.replace(
                str(temporary),
                str(self.status_file),
            )

        finally:
            try:
                if temporary.exists():
                    temporary.unlink()
            except Exception:
                pass

    def pop_command(self):
        if not self.command_file.exists():
            return None

        stat = self.command_file.stat()

        stamp = (
            stat.st_mtime_ns,
            stat.st_size,
        )

        if stamp == self.last_stamp:
            return None

        payload = json.loads(
            self.command_file.read_text(
                encoding="utf-8"
            )
        )

        command_id = str(
            payload.get("id")
            or int(time.time() * 1000)
        )

        self.last_stamp = stamp
        self.last_id = command_id

        start = parse_vec3(
            payload.get("start"),
            "start",
        )

        end = parse_vec3(
            payload.get("end"),
            "end",
        )

        frame = str(
            payload.get("frame", "world")
        ).strip().lower()

        if frame not in (
            "world",
            "robot_local",
            "base",
            "base_link",
        ):
            raise RuntimeError(
                f"Unsupported frame: {frame!r}"
            )

        close_positions, close_source = (
            parse_gripper_close(payload)
        )

        return {
            "id": command_id,
            "frame": frame,
            "start": start,
            "end": end,
            "gripper_close": close_positions,
            "gripper_close_source": close_source,
            "raw": payload,
        }


def coordinate_to_world(
    start,
    end,
    frame,
):
    if frame == "world":
        return (
            np.asarray(start, dtype=float).copy(),
            np.asarray(end, dtype=float).copy(),
        )

    return (
        robot_local_to_world_xyz(start),
        robot_local_to_world_xyz(end),
    )


# =============================================================================
# World / Robot 초기화
# =============================================================================

async def wait_updates(count=1):
    app = omni.kit.app.get_app()

    for _ in range(max(1, int(count))):
        await app.next_update_async()


def register_robot(world):
    ee_path = find_prim_path_by_name(
        ROBOT_CONTAINER_PRIM_PATH,
        EE_LINK_NAME,
    )

    if ee_path is None:
        raise RuntimeError(
            f"{EE_LINK_NAME} was not found under "
            f"{ROBOT_CONTAINER_PRIM_PATH}"
        )

    print(
        "[ROBOT] end effector:",
        ee_path,
    )

    for joint_name in GRIPPER_JOINTS:
        print(
            f"[ROBOT] gripper joint {joint_name}:",
            find_prim_path_by_name(
                ROBOT_CONTAINER_PRIM_PATH,
                joint_name,
            ),
        )

    gripper = ParallelGripper(
        end_effector_prim_path=ee_path,
        joint_prim_names=GRIPPER_JOINTS,
        joint_opened_positions=GRIPPER_OPEN.copy(),
        joint_closed_positions=(
            GRIPPER_CLOSE_DEFAULT.copy()
        ),
        action_deltas=GRIPPER_DELTA.copy(),
    )

    robot = SingleManipulator(
        prim_path=MANIPULATOR_PRIM_PATH,
        name="m0609_inplace_robot",
        end_effector_prim_path=ee_path,
        gripper=gripper,
    )

    world.scene.add(robot)

    return robot


def initialize_gripper(robot, world):
    robot.initialize()

    robot.gripper.initialize(
        physics_sim_view=world.physics_sim_view,
        articulation_apply_action_func=robot.apply_action,
        get_joint_positions_func=robot.get_joint_positions,
        set_joint_positions_func=robot.set_joint_positions,
        dof_names=robot.dof_names,
    )

    configure_gripper_open(robot)
    configure_gripper_close(
        robot,
        GRIPPER_CLOSE_DEFAULT,
    )

    open_gripper(robot)


# =============================================================================
# 메인 인플레이스 제어 루프
# =============================================================================

async def run_m0609_inplace():
    setattr(
        builtins,
        "_M0609_INPLACE_RUNNING",
        True,
    )

    world = None
    robot = None
    controller = None
    command_interface = FileCommandInterface()

    active = False
    active_command = None
    picking_position = None
    placing_position = None

    arm_joint_indices = None
    pre_pick_arm_positions = None

    returning_home = False
    return_started_time = None
    return_hold_count = 0

    pick_settle_started = None
    pick_settle_done = False

    grip_hold_started = None
    grip_hold_done = False

    last_wait_status = 0.0
    last_debug_log = 0.0

    try:
        print("\n" + "=" * 80)
        print("[M0609 IN-PLACE PICK & PLACE START]")
        print("=" * 80)

        required_files = [
            Path(M0609_URDF_PATH),
            Path(M0609_DESCRIPTION_PATH),
            Path(M0609_RMPFLOW_CONFIG_PATH),
        ]

        for required_file in required_files:
            if not required_file.exists():
                raise RuntimeError(
                    f"Required file does not exist: "
                    f"{required_file}"
                )

        stage = omni.usd.get_context().get_stage()

        robot_prim = stage.GetPrimAtPath(
            ROBOT_CONTAINER_PRIM_PATH
        )

        if not robot_prim.IsValid():
            raise RuntimeError(
                "Current Stage does not contain M0609: "
                f"{ROBOT_CONTAINER_PRIM_PATH}"
            )

        timeline = (
            omni.timeline.get_timeline_interface()
        )

        # 반드시 Nav2 주행 전에 실행한다.
        # 초기화를 위해 Timeline을 정지하고 World reset을 1회 수행한다.
        if timeline.is_playing():
            print(
                "[INIT] Timeline was playing. "
                "Stopping before one-time initialization."
            )

            timeline.stop()
            await wait_updates(5)

        fix_articulation_root_to_base_link()
        configure_drives()

        world = World.instance()

        if world is None:
            world = World(
                stage_units_in_meters=1.0
            )

            await (
                world
                .initialize_simulation_context_async()
            )

        robot = register_robot(world)

        print(
            "[INIT] Reset current World once. "
            "Run this script before Nav2."
        )

        await world.reset_async()
        await wait_updates(10)

        initialize_gripper(
            robot,
            world,
        )

        print(
            "[ROBOT] num_dof:",
            robot.num_dof,
        )

        print(
            "[ROBOT] dof_names:",
            list(robot.dof_names),
        )

        missing_arm_joints = [
            name
            for name in ARM_JOINT_NAMES
            if name not in robot.dof_names
        ]

        if missing_arm_joints:
            raise RuntimeError(
                "M0609 arm DOF names were not found: "
                f"{missing_arm_joints}; "
                f"available={list(robot.dof_names)}"
            )

        arm_joint_indices = np.array(
            [
                robot.dof_names.index(name)
                for name in ARM_JOINT_NAMES
            ],
            dtype=np.int32,
        )

        print(
            "[ROBOT] arm_joint_indices:",
            arm_joint_indices.tolist(),
        )

        controller = PickPlaceController(
            name=(
                "m0609_inplace_"
                "pick_place_controller"
            ),
            gripper=robot.gripper,
            robot_articulation=robot,
            end_effector_initial_height=(
                END_EFFECTOR_INITIAL_HEIGHT
            ),
            events_dt=EVENTS_DT,
            urdf_path=M0609_URDF_PATH,
            robot_description_path=(
                M0609_DESCRIPTION_PATH
            ),
            rmpflow_config_path=(
                M0609_RMPFLOW_CONFIG_PATH
            ),
            end_effector_frame_name=(
                EE_LINK_NAME
            ),
        )

        sync_motion_policy_base_to_world(
            controller,
            verbose=True,
        )

        open_gripper(robot)

        timeline.play()
        await wait_updates(10)

        command_interface.publish_status(
            state="waiting_command",
            message=(
                "M0609 in-place controller ready; "
                "waiting for start/end command"
            ),
        )

        print("\n" + "=" * 80)
        print("[READY]")
        print("command:", PICK_LOAD_COMMAND_FILE)
        print("status :", PICK_LOAD_STATUS_FILE)
        print("robot  :", MANIPULATOR_PRIM_PATH)
        print("frame  : world or robot_local")
        print("=" * 80)

        while True:
            await wait_updates(1)

            if not timeline.is_playing():
                continue

            try:
                incoming = (
                    command_interface.pop_command()
                )

            except Exception as exc:
                print(
                    "[COMMAND ERROR]",
                    exc,
                )

                command_interface.publish_status(
                    state="command_error",
                    error=str(exc),
                )

                await asyncio.sleep(0.1)
                continue

            if incoming is not None:
                active_command = incoming

                (
                    picking_position,
                    placing_position,
                ) = coordinate_to_world(
                    incoming["start"],
                    incoming["end"],
                    incoming["frame"],
                )

                print("\n" + "=" * 80)
                print("[NEW COMMAND]")
                print("id       :", incoming["id"])
                print("frame    :", incoming["frame"])
                print(
                    "pick WORLD:",
                    format_np(picking_position),
                )
                print(
                    "drop WORLD:",
                    format_np(placing_position),
                )
                print(
                    "pick local:",
                    format_np(
                        world_to_robot_local_xyz(
                            picking_position
                        )
                    ),
                )
                print(
                    "drop local:",
                    format_np(
                        world_to_robot_local_xyz(
                            placing_position
                        )
                    ),
                )
                print(
                    "gripper  :",
                    format_np(
                        incoming["gripper_close"]
                    ),
                    incoming[
                        "gripper_close_source"
                    ],
                )
                print("=" * 80)

                current_all_joint_positions = np.asarray(
                    robot.get_joint_positions(),
                    dtype=float,
                )

                pre_pick_arm_positions = (
                    current_all_joint_positions[
                        arm_joint_indices
                    ].copy()
                )

                returning_home = False
                return_started_time = None
                return_hold_count = 0

                print(
                    "[PRE-PICK JOINT STATE] arm:",
                    format_np(pre_pick_arm_positions),
                )

                controller.reset()

                sync_motion_policy_base_to_world(
                    controller,
                    verbose=True,
                )

                configure_gripper_close(
                    robot,
                    incoming["gripper_close"],
                )

                open_gripper(robot)

                await wait_updates(15)

                active = True

                pick_settle_started = None
                pick_settle_done = False

                grip_hold_started = None
                grip_hold_done = False

                command_interface.publish_status(
                    state="running",
                    id=incoming["id"],
                    frame=incoming["frame"],
                    start=incoming[
                        "start"
                    ].tolist(),
                    end=incoming[
                        "end"
                    ].tolist(),
                    pick_position_world=(
                        picking_position.tolist()
                    ),
                    drop_position_world=(
                        placing_position.tolist()
                    ),
                    message=(
                        "M0609 Pick & Place running"
                    ),
                )

            if not active:
                now = time.time()

                if now - last_wait_status > 2.0:
                    command_interface.publish_status(
                        state="waiting_command",
                        message=(
                            "M0609 in-place controller "
                            "ready; waiting for command"
                        ),
                    )

                    last_wait_status = now

                continue

            # -------------------------------------------------------------
            # Pick & Place 완료 후, 작업 시작 전 arm joint state로 복귀
            # -------------------------------------------------------------
            if returning_home:
                if pre_pick_arm_positions is None:
                    raise RuntimeError(
                        "pre_pick_arm_positions is missing"
                    )

                current_all_joint_positions = np.asarray(
                    robot.get_joint_positions(),
                    dtype=float,
                )

                current_arm_positions = (
                    current_all_joint_positions[
                        arm_joint_indices
                    ]
                )

                return_error = (
                    pre_pick_arm_positions
                    - current_arm_positions
                )

                max_error = float(
                    np.max(np.abs(return_error))
                )

                open_gripper(robot)

                if max_error <= RETURN_TOLERANCE_RAD:
                    return_hold_count += 1

                    if return_hold_count >= RETURN_HOLD_STEPS:
                        print(
                            "[RETURN DONE] Restored pre-pick "
                            "arm joint state."
                        )

                        command_interface.publish_status(
                            state="done",
                            id=(
                                active_command["id"]
                                if active_command
                                else None
                            ),
                            frame=(
                                active_command["frame"]
                                if active_command
                                else None
                            ),
                            pick_position_world=(
                                picking_position.tolist()
                            ),
                            drop_position_world=(
                                placing_position.tolist()
                            ),
                            returned_to_pre_pick=True,
                            final_max_joint_error_rad=(
                                max_error
                            ),
                            message=(
                                "Pick & Place completed and "
                                "M0609 returned to pre-pick "
                                "joint state"
                            ),
                        )

                        active = False
                        active_command = None
                        picking_position = None
                        placing_position = None
                        pre_pick_arm_positions = None

                        returning_home = False
                        return_started_time = None
                        return_hold_count = 0

                    continue

                return_hold_count = 0

                if (
                    return_started_time is not None
                    and time.time() - return_started_time
                    > RETURN_TIMEOUT_SEC
                ):
                    raise RuntimeError(
                        "Return to pre-pick joint state "
                        f"timed out; max_error={max_error:.4f} rad"
                    )

                next_arm_positions = (
                    current_arm_positions
                    + np.clip(
                        return_error,
                        -RETURN_MAX_STEP_RAD,
                        RETURN_MAX_STEP_RAD,
                    )
                )

                return_action = ArticulationAction(
                    joint_positions=next_arm_positions,
                    joint_indices=arm_joint_indices,
                )

                robot.apply_action(return_action)

                now = time.time()

                if now - last_debug_log > 0.50:
                    print(
                        "[RETURNING] "
                        f"max_error={max_error:.4f} rad "
                        f"current={format_np(current_arm_positions)} "
                        f"target={format_np(pre_pick_arm_positions)}"
                    )
                    last_debug_log = now

                continue

            if SYNC_MOTION_POLICY_BASE_EVERY_STEP:
                sync_motion_policy_base_to_world(
                    controller,
                    verbose=False,
                )

            event = (
                controller.get_current_event()
            )

            current_joint_positions = np.asarray(
                robot.get_joint_positions(),
                dtype=float,
            )

            if (
                SEPARATE_DESCENT_AND_GRIP
                and event == 2
                and not pick_settle_done
            ):
                if pick_settle_started is None:
                    pick_settle_started = (
                        time.time()
                    )

                    print(
                        "[PICK SETTLE] waiting "
                        "before closing gripper"
                    )

                elapsed = (
                    time.time()
                    - pick_settle_started
                )

                ee_position, _ = (
                    robot.end_effector
                    .get_world_pose()
                )

                expected_ee_position = (
                    picking_position
                    + EE_OFFSET
                )

                xy_error = float(
                    np.linalg.norm(
                        np.asarray(
                            ee_position[:2]
                        )
                        - expected_ee_position[:2]
                    )
                )

                z_error = abs(
                    float(ee_position[2])
                    - float(
                        expected_ee_position[2]
                    )
                )

                near_pick = (
                    xy_error
                    <= PICK_SETTLE_XY_TOL_M
                    and z_error
                    <= PICK_SETTLE_Z_TOL_M
                )

                ready = (
                    (
                        elapsed
                        >= PICK_SETTLE_HOLD_SEC
                        and near_pick
                    )
                    or elapsed
                    >= PICK_SETTLE_MAX_WAIT_SEC
                )

                if not ready:
                    open_gripper(robot)
                    continue

                pick_settle_done = True

                print(
                    "[PICK SETTLE DONE]",
                    f"xy={xy_error:.4f}",
                    f"z={z_error:.4f}",
                )

            if (
                SEPARATE_DESCENT_AND_GRIP
                and event == 4
                and not grip_hold_done
            ):
                if grip_hold_started is None:
                    grip_hold_started = (
                        time.time()
                    )

                    print(
                        "[GRIP HOLD] holding "
                        "before lift"
                    )

                elapsed = (
                    time.time()
                    - grip_hold_started
                )

                if elapsed < GRIP_SETTLE_HOLD_SEC:
                    continue

                grip_hold_done = True

                print(
                    "[GRIP HOLD DONE]"
                )

            actions = controller.forward(
                picking_position=(
                    picking_position
                ),
                placing_position=(
                    placing_position
                ),
                current_joint_positions=(
                    current_joint_positions
                ),
                end_effector_offset=(
                    EE_OFFSET
                ),
            )

            robot.apply_action(actions)

            if event >= RELEASE_OPEN_EVENT:
                open_gripper(robot)

            now = time.time()

            if now - last_debug_log > 0.50:
                ee_position, _ = (
                    robot.end_effector
                    .get_world_pose()
                )

                print(
                    f"[RUN event={event}] "
                    f"EE={format_np(ee_position)}"
                )

                last_debug_log = now

            if controller.is_done():
                print(
                    "[DONE] Controller finished. "
                    "Opening gripper."
                )

                for _ in range(
                    RELEASE_OPEN_HOLD_STEPS
                ):
                    open_gripper(robot)
                    await wait_updates(1)

                for _ in range(
                    POST_DROP_SETTLE_STEPS
                ):
                    open_gripper(robot)
                    await wait_updates(1)

                controller.reset()
                open_gripper(robot)

                returning_home = True
                return_started_time = time.time()
                return_hold_count = 0

                command_interface.publish_status(
                    state="returning_home",
                    id=(
                        active_command["id"]
                        if active_command
                        else None
                    ),
                    frame=(
                        active_command["frame"]
                        if active_command
                        else None
                    ),
                    pick_position_world=(
                        picking_position.tolist()
                    ),
                    drop_position_world=(
                        placing_position.tolist()
                    ),
                    message=(
                        "Pick & Place completed; "
                        "returning to pre-pick joint state"
                    ),
                )

                print(
                    "[RETURN START] Moving M0609 back to "
                    "the saved pre-pick arm joint state."
                )

    except asyncio.CancelledError:
        print(
            "[M0609 IN-PLACE] task cancelled"
        )

    except Exception as exc:
        print("\n" + "=" * 80)
        print("[M0609 IN-PLACE FATAL]")
        print(type(exc).__name__, str(exc))
        print("=" * 80)

        traceback.print_exc()

        try:
            command_interface.publish_status(
                state="error",
                error=(
                    f"{type(exc).__name__}: "
                    f"{exc}"
                ),
            )
        except Exception:
            pass

    finally:
        setattr(
            builtins,
            "_M0609_INPLACE_RUNNING",
            False,
        )


# =============================================================================
# Script Editor 시작점
# =============================================================================

if getattr(
    builtins,
    "_M0609_INPLACE_RUNNING",
    False,
):
    print(
        "[M0609 IN-PLACE] already running. "
        "Do not run this script twice."
    )

else:
    task = asyncio.ensure_future(
        run_m0609_inplace()
    )

    setattr(
        builtins,
        "_M0609_INPLACE_TASK",
        task,
    )
