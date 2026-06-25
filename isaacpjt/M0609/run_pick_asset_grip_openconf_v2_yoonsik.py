from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# -----------------------------------------------------------------------------
# Isaac Sim 5.1.0 / M0609 sequential asset pick -> blue place -> 3s pop
# Safe-grip patch: bbox collision proxy + asset-size based close + descent/grip separation.
# Robot base is mounted on a small black pedestal at z=0.48.
# Objects are spawned on a dedicated black support block: bbox bottom z = 0.15.
# Blue place area is moved to (-0.5, 0.0, 0.6) with its own support block.
# -----------------------------------------------------------------------------
# Architecture
#   1) Spawn one asset only.
#   2) Grip and move it to the blue target.
#   3) If it is placed correctly, wait 3 seconds, then pop it away.
#      Pop means: disable rigid body/collision, make invisible, move to inactive area.
#      This avoids runtime RemovePrim crashes while making the object disappear.
#   4) If placement fails, retry the same asset once.
#   5) If it fails again, pop/skip it and continue with the next asset.
# -----------------------------------------------------------------------------
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import omni.client
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from isaacsim.core.api import World
from isaacsim.core.api.materials.physics_material import PhysicsMaterial
from isaacsim.core.api.objects import VisualCuboid
try:
    from isaacsim.core.api.objects import FixedCuboid
except Exception:
    FixedCuboid = None
from isaacsim.core.api.tasks import BaseTask
from isaacsim.core.prims import SingleGeometryPrim
from isaacsim.robot.manipulators.grippers import ParallelGripper
from isaacsim.robot.manipulators.manipulators import SingleManipulator

# =============================================================================
# Local path setup
# =============================================================================
# 이 파일은 원래 "스크립트가 들어있는 폴더" 기준으로 rmpflow, URDF, USD를 찾도록
# 작성되어 있다. 다른 PC에서 가져온 파일을 내 컴퓨터에서 바로 실행하기 쉽게
# M0609_PROJECT_DIR 환경변수와 윤식 PC 기본 경로를 추가했다.
#
# 기본 프로젝트 폴더:
#   /home/yoonsik/cobot3_ws/isaacpjt/M0609
#
# 폴더 구조 예:
#   M0609/
#   ├── run_pick_asset_grip_openconf_v2_yoonsik.py
#   ├── Collected_m0609_camera/m0609_camera.usd
#   ├── doosan-robot2/urdf/m0609_isaac_sim.urdf
#   └── rmpflow/
#       ├── m0609_pick_place_controller.py
#       ├── m0609_description.yaml
#       └── m0609_rmpflow_common.yaml


def _resolve_project_dir() -> Path:
    candidates = []

    env_project_dir = os.environ.get("M0609_PROJECT_DIR", "").strip()
    if env_project_dir:
        candidates.append(Path(env_project_dir).expanduser())

    # 1순위: 이 python 파일이 있는 폴더
    candidates.append(Path(__file__).resolve().parent)

    # 2순위: 윤식 PC에서 현재 보이는 프로젝트 폴더
    candidates.append(Path.home() / "cobot3_ws" / "isaacpjt" / "M0609")

    for candidate in candidates:
        candidate = candidate.expanduser()
        if (candidate / "rmpflow").exists() and (candidate / "doosan-robot2").exists():
            return candidate.resolve()

    # 못 찾으면 첫 번째 후보를 사용하고, 아래 required path check에서 명확한 에러를 낸다.
    return candidates[0].expanduser().resolve()


_THIS_DIR = _resolve_project_dir()
RMPFLOW_DIR = str(_THIS_DIR / "rmpflow")
for _path in (str(_THIS_DIR), RMPFLOW_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _resolve_required_path(env_name: str, relative_path: str, search_pattern: str | None = None) -> str:
    """환경변수 override → 프로젝트 상대경로 → 프로젝트 내부 검색 순서로 필수 파일을 찾는다."""
    candidates = []

    env_value = os.environ.get(env_name, "").strip()
    if env_value:
        candidates.append(Path(env_value).expanduser())

    candidates.append(_THIS_DIR / relative_path)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())

    if search_pattern:
        matches = sorted(_THIS_DIR.rglob(search_pattern))
        if matches:
            return str(matches[0].resolve())

    checked = "\n".join(f"    - {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        f"[PATH ERROR] {env_name}에 해당하는 파일을 찾지 못했습니다.\n"
        f"  PROJECT_DIR = {_THIS_DIR}\n"
        f"  checked:\n{checked}\n"
        f"  해결: 파일을 위 구조에 맞게 두거나, {env_name}=절대경로 환경변수로 지정하세요."
    )


from m0609_pick_place_controller import PickPlaceController


# ╔══════════════════════════════════════════════════════════════╗
# ║  A. Robot / controller parameters                           ║
# ╚══════════════════════════════════════════════════════════════╝
USD_PATH = os.environ.get(
    "SCENE_USD_PATH",
    "/home/yoonsik/cobot3_ws/isaacpjt/M0609/enabled_check_finish3.usd"
)

ROBOT_PRIM_PATH = os.environ.get(
    "ROBOT_PRIM_PATH",
    "/World/m0609_camera/m0609"
)

EE_LINK_NAME = "link_6"
GRIPPER_JOINTS = ["finger_joint", "right_inner_knuckle_joint"]

M0609_URDF_PATH = _resolve_required_path(
    "M0609_URDF_PATH",
    "doosan-robot2/urdf/m0609_isaac_sim.urdf",
    "m0609_isaac_sim.urdf",
)
M0609_DESCRIPTION_PATH = _resolve_required_path(
    "M0609_DESCRIPTION_PATH",
    "rmpflow/m0609_description.yaml",
    "m0609_description.yaml",
)
M0609_RMPFLOW_CONFIG_PATH = _resolve_required_path(
    "M0609_RMPFLOW_CONFIG_PATH",
    "rmpflow/m0609_rmpflow_common.yaml",
    "m0609_rmpflow_common.yaml",
)
print(f"[PATH] PROJECT_DIR = {_THIS_DIR}")
print(f"[PATH] USD         = {USD_PATH}")
print(f"[PATH] URDF        = {M0609_URDF_PATH}")
print(f"[PATH] RMPFLOW     = {M0609_RMPFLOW_CONFIG_PATH}")

DRIVE_STIFFNESS = 1e8
DRIVE_DAMPING = 1e4
DRIVE_MAX_FORCE = 1e8

# 10cm open 기준. 현재 gripper 모델에서는 joint=0.0이 최대 open 상태로 쓰인다.
# 실제 모델에서 10cm open에 해당하는 joint 값이 다르면 GRIPPER_OPEN_JOINT_AT_10CM만 조정한다.
GRIPPER_OPEN_JOINT_AT_10CM = float(os.environ.get("GRIPPER_OPEN_JOINT_AT_10CM", "0.0"))
GRIPPER_OPEN = [GRIPPER_OPEN_JOINT_AT_10CM, GRIPPER_OPEN_JOINT_AT_10CM]
GRIPPER_CLOSE = [0.5, 0.5]
GRIPPER_DELTA = [-0.5, -0.5]

# -----------------------------------------------------------------------------
# Safe grip parameters
# -----------------------------------------------------------------------------
# 기존 GRIPPER_CLOSE=[0.5,0.5]는 모든 물체에 대해 완전히 닫히기 때문에,
# 얇은 mesh/box류 에셋을 관통할 수 있다. 아래 옵션을 켜면 bbox로 측정한
# object width에 맞춰 closed joint target을 매 asset마다 낮춘다.
SAFE_GRIPPER_CLOSE_ENABLED = os.environ.get("SAFE_GRIPPER_CLOSE_ENABLED", "1").lower() in ("1", "true", "yes")
GRIPPER_CLOSE_AT_ZERO_WIDTH = float(os.environ.get("GRIPPER_CLOSE_AT_ZERO_WIDTH", "0.50"))
GRIPPER_CLOSE_AT_MAX_WIDTH = float(os.environ.get("GRIPPER_CLOSE_AT_MAX_WIDTH", "0.12"))
GRIPPER_CLOSE_MIN = float(os.environ.get("GRIPPER_CLOSE_MIN", "0.08"))
GRIPPER_CLOSE_MAX = float(os.environ.get("GRIPPER_CLOSE_MAX", "0.50"))
# object width보다 이 값만큼 더 닫아서 contact를 만들되, 과도한 관통은 피한다.
# 기존 0.006m는 일부 asset에서 너무 깊게 잡혀서, 기본값을 0.003m로 낮춘다.
GRIPPER_CONTACT_MARGIN_M = float(os.environ.get("GRIPPER_CONTACT_MARGIN_M", "0.003"))

# Release/open 안정화. event=7 이후와 controller 완료 직후 gripper를 강제로 10cm open 상태로 유지한다.
RELEASE_FORCE_OPEN_GRIPPER = os.environ.get("RELEASE_FORCE_OPEN_GRIPPER", "1").lower() in ("1", "true", "yes")
RELEASE_OPEN_EVENT = int(os.environ.get("RELEASE_OPEN_EVENT", "7"))
RELEASE_OPEN_HOLD_STEPS = int(os.environ.get("RELEASE_OPEN_HOLD_STEPS", "60"))

# Hollow/open mesh가 실제 collision에서 뚫리는 것을 막기 위해 bbox 기반 invisible
# collision proxy를 root rigid body의 child collider로 추가한다.
CREATE_GRIP_BBOX_COLLISION_PROXY = os.environ.get("CREATE_GRIP_BBOX_COLLISION_PROXY", "1").lower() in ("1", "true", "yes")
GRIP_BBOX_PROXY_SHRINK_M = float(os.environ.get("GRIP_BBOX_PROXY_SHRINK_M", "0.002"))

# 내려가면서 잡는 문제를 막기 위해 event=2(close) 진입 시 EE가 pick 위치 근처에
# 안정화될 때까지 controller.forward() 호출을 잠시 멈춘다.
SEPARATE_DESCENT_AND_GRIP = os.environ.get("SEPARATE_DESCENT_AND_GRIP", "1").lower() in ("1", "true", "yes")
PICK_SETTLE_HOLD_SEC = float(os.environ.get("PICK_SETTLE_HOLD_SEC", "0.35"))
PICK_SETTLE_MAX_WAIT_SEC = float(os.environ.get("PICK_SETTLE_MAX_WAIT_SEC", "2.0"))
PICK_SETTLE_XY_TOL_M = float(os.environ.get("PICK_SETTLE_XY_TOL_M", "0.035"))
PICK_SETTLE_Z_TOL_M = float(os.environ.get("PICK_SETTLE_Z_TOL_M", "0.045"))
GRIP_SETTLE_HOLD_SEC = float(os.environ.get("GRIP_SETTLE_HOLD_SEC", "0.45"))

FINGER_STATIC = float(os.environ.get("FINGER_STATIC", "2.5"))
FINGER_DYNAMIC = float(os.environ.get("FINGER_DYNAMIC", "2.0"))
TARGET_STATIC = float(os.environ.get("TARGET_STATIC", "2.0"))
TARGET_DYNAMIC = float(os.environ.get("TARGET_DYNAMIC", "1.5"))

# 현재 PickPlaceController는 grasp yaw를 직접 받지 않으므로 pick/drop point만 넘긴다.
EE_OFFSET_Z_M = float(os.environ.get("EE_OFFSET_Z_M", "0.22"))
EE_OFFSET = np.array([0.0, 0.0, EE_OFFSET_Z_M], dtype=float)

# 10단계 타이밍: 기존 controller event 구조를 유지한다.
EVENTS_DT = [
    0.006,   # 0. 접근 이동: 약간 느리게
    0.002,   # 1. 하강: 충분히 내려간 뒤 close event로 넘어가도록 느리게
    0.012,   # 2. gripper close 시작. 실제 close 전에는 별도 settle gate를 둔다.
    0.06,    # 3. 닫힘 유지
    0.002,   # 4. 들어올리기
    0.004,   # 5. Place 위치로 이동: high transfer를 위해 느리게
    0.0015,  # 6. 하강
    1,       # 7. 그리퍼 열기 대기
    0.006,   # 8. 상승
    0.06,    # 9. 복귀
]


# ╔══════════════════════════════════════════════════════════════╗
# ║  B. Sequential asset parameters                             ║
# ╚══════════════════════════════════════════════════════════════╝
# 기본 순서. 요청한 이름 그대로 써도 내부에서 폴더명에 맞게 정규화한다.
# 실행 시 환경변수로 변경 가능:
#   ASSET_SEQUENCE=Box,Mug,Teddy_bear,toytruck ./run_pick_asset_spawn_pop_sequence.sh
# toytruck을 제외하려면:
#   ASSET_SEQUENCE=Box,Mug,Teddy_bear ./run_pick_asset_spawn_pop_sequence.sh
ASSET_SEQUENCE_ENV = os.environ.get("ASSET_SEQUENCE", "Box,Mug,Teddy_bear,toytruck")

TARGET_OBJECT_NAME = "target_object"
SEQUENCE_ROOT_PATH = "/World/spawn_pop_targets"

ISAACLAB_OBJECTS_ROOT_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/5.1/Isaac/IsaacLab/Objects"
)

ASSET_FOLDER_BY_NAME = {
    "Box": f"{ISAACLAB_OBJECTS_ROOT_URL}/Box/",
    "Mug": f"{ISAACLAB_OBJECTS_ROOT_URL}/Mug/",
    "Teddy_Bear": f"{ISAACLAB_OBJECTS_ROOT_URL}/Teddy_Bear/",
    "ToyTruck": f"{ISAACLAB_OBJECTS_ROOT_URL}/ToyTruck/",
}

ASSET_PREFERRED_USD_BY_NAME = {
    "Box": ["box.usd", "Box.usd"],
    "Mug": ["mug.usd", "Mug.usd"],
    "Teddy_Bear": ["teddy_bear.usd", "Teddy_Bear.usd", "teddy.usd"],
    "ToyTruck": ["toy_truck.usd", "toy_truck_02.usd", "ToyTruck.usd"],
}

ASSET_MASS_BY_NAME = {
    "Box": float(os.environ.get("BOX_MASS", "0.05")),
    "Mug": float(os.environ.get("MUG_MASS", "0.08")),
    "Teddy_Bear": float(os.environ.get("TEDDY_BEAR_MASS", "0.06")),
    "ToyTruck": float(os.environ.get("TOYTRUCK_MASS", "0.12")),
}

# 그리퍼 폭 100 mm 기준. 에셋이 더 크면 XY 최대 폭이 AUTO_SCALE_TARGET_XY_MAX_M가 되도록 줄인다.
GRIPPER_MAX_WIDTH_M = float(os.environ.get("GRIPPER_MAX_WIDTH_M", "0.100"))
GRIPPER_OPEN_WIDTH_M = float(os.environ.get("GRIPPER_OPEN_WIDTH_M", "0.100"))
GRIPPER_MIN_WIDTH_M = float(os.environ.get("GRIPPER_MIN_WIDTH_M", "0.005"))
AUTO_SCALE_TO_GRIPPER = os.environ.get("AUTO_SCALE_TO_GRIPPER", "1").lower() in ("1", "true", "yes")
AUTO_SCALE_TARGET_XY_MAX_M = float(os.environ.get("AUTO_SCALE_TARGET_XY_MAX_M", "0.075"))
TARGET_ASSET_INITIAL_SCALE = np.array([1.0, 1.0, 1.0], dtype=float)

# 로봇은 검은 pedestal 위에 고정된 것으로 취급한다.
# 물체는 별도 black support block 위, bbox bottom z=0.15에서 spawn한다.
# Blue place area는 별도 support block 위 z=0.6에 둔다.
ROBOT_BASE_Z = float(os.environ.get("ROBOT_BASE_Z", "0.48"))

# Backward compatibility: 기존 OBJECT_GROUND_Z 환경변수가 있으면 spawn surface로 해석한다.
SPAWN_SURFACE_Z = float(os.environ.get("SPAWN_SURFACE_Z", os.environ.get("OBJECT_GROUND_Z", "0.15")))
TARGET_GROUND_Z = SPAWN_SURFACE_Z

# 검은색 robot mount/pedestal. top surface가 ROBOT_BASE_Z가 되도록 만든다.
# 요청값: center x/y = 0,0, size x=0.3, y=0.5, height=0.48.
AMR_TOP_Z = float(os.environ.get("AMR_TOP_Z", str(ROBOT_BASE_Z)))
AMR_BASE_PRIM_PATH = os.environ.get("AMR_BASE_PRIM_PATH", "/World/amr_black_mount_block")
AMR_BASE_HEIGHT_M = float(os.environ.get("AMR_BASE_HEIGHT_M", str(ROBOT_BASE_Z)))
AMR_BASE_SIZE_X_M = float(os.environ.get("AMR_BASE_SIZE_X_M", "0.30"))
AMR_BASE_SIZE_Y_M = float(os.environ.get("AMR_BASE_SIZE_Y_M", "0.50"))
AMR_BASE_CENTER_X = float(os.environ.get("AMR_BASE_CENTER_X", "0.00"))
AMR_BASE_CENTER_Y = float(os.environ.get("AMR_BASE_CENTER_Y", "0.00"))
AMR_BASE_COLLISION = os.environ.get("AMR_BASE_COLLISION", "1").lower() in ("1", "true", "yes")

# 물체 spawn support block. top surface가 SPAWN_SURFACE_Z=0.15가 되도록 만든다.
SPAWN_SUPPORT_ENABLE = os.environ.get("SPAWN_SUPPORT_ENABLE", "1").lower() in ("1", "true", "yes")
SPAWN_SUPPORT_PRIM_PATH = os.environ.get("SPAWN_SUPPORT_PRIM_PATH", "/World/object_spawn_black_support_block")
SPAWN_SUPPORT_HEIGHT_M = float(os.environ.get("SPAWN_SUPPORT_HEIGHT_M", str(SPAWN_SURFACE_Z)))
SPAWN_SUPPORT_SIZE_X_M = float(os.environ.get("SPAWN_SUPPORT_SIZE_X_M", "0.30"))
SPAWN_SUPPORT_SIZE_Y_M = float(os.environ.get("SPAWN_SUPPORT_SIZE_Y_M", "0.30"))
SPAWN_SUPPORT_CENTER_X = float(os.environ.get("SPAWN_SUPPORT_CENTER_X", os.environ.get("TARGET_SPAWN_X", "0.30")))
SPAWN_SUPPORT_CENTER_Y = float(os.environ.get("SPAWN_SUPPORT_CENTER_Y", os.environ.get("TARGET_SPAWN_Y", "0.40")))
SPAWN_SUPPORT_COLLISION = os.environ.get("SPAWN_SUPPORT_COLLISION", "1").lower() in ("1", "true", "yes")

# Blue place support block. blue marker가 공중에 떠 있지 않도록 별도 black support를 만든다.
BLUE_PLACE_SUPPORT_ENABLE = os.environ.get("BLUE_PLACE_SUPPORT_ENABLE", "1").lower() in ("1", "true", "yes")
BLUE_PLACE_SUPPORT_PRIM_PATH = os.environ.get("BLUE_PLACE_SUPPORT_PRIM_PATH", "/World/blue_place_black_support_block")
BLUE_PLACE_SUPPORT_HEIGHT_M = float(os.environ.get("BLUE_PLACE_SUPPORT_HEIGHT_M", "0.60"))
BLUE_PLACE_SUPPORT_SIZE_X_M = float(os.environ.get("BLUE_PLACE_SUPPORT_SIZE_X_M", "0.30"))
BLUE_PLACE_SUPPORT_SIZE_Y_M = float(os.environ.get("BLUE_PLACE_SUPPORT_SIZE_Y_M", "0.30"))
BLUE_PLACE_SUPPORT_COLLISION = os.environ.get("BLUE_PLACE_SUPPORT_COLLISION", "1").lower() in ("1", "true", "yes")

# 기존 USD나 예전 스크립트에서 남는 빨간 cube/target_cube를 제거한다.
CLEANUP_OLD_SCENE_ARTIFACTS = os.environ.get("CLEANUP_OLD_SCENE_ARTIFACTS", "1").lower() in ("1", "true", "yes")
OLD_SCENE_ARTIFACT_PATHS = [
    "/World/red_block",
    "/World/target_cube",
    "/World/green_place_marker",
    "/World/sequence_targets",
    "/World/spawn_pop_targets",
]

# controller가 복귀/초기 높이로 쓰는 값. AMR 상판 + 30cm를 기본값으로 둔다.
END_EFFECTOR_INITIAL_HEIGHT = float(os.environ.get(
    "END_EFFECTOR_INITIAL_HEIGHT",
    # blue place가 z=0.6에 있으므로 transfer 중 pedestal/robot self collision을 줄이기 위해
    # 기존보다 높은 기본 높이를 사용한다.
    "1.10",
))

# 매번 같은 pick 위치에 에셋을 하나씩 소환한다.
TARGET_SPAWN_XY = np.array([
    float(os.environ.get("TARGET_SPAWN_X", "0.30")),
    float(os.environ.get("TARGET_SPAWN_Y", "0.40")),
], dtype=float)
TARGET_SPAWN_POS = np.array([TARGET_SPAWN_XY[0], TARGET_SPAWN_XY[1], TARGET_GROUND_Z], dtype=float)

# 파란 지점. 요청 좌표: (-0.5, 0.0, 0.6).
BLUE_PLACE_XY = np.array([
    float(os.environ.get("BLUE_PLACE_X", "-0.50")),
    float(os.environ.get("BLUE_PLACE_Y", "0.00")),
], dtype=float)
BLUE_PLACE_Z = float(os.environ.get("BLUE_PLACE_Z", "0.60"))
BLUE_PLACE_POS = np.array([BLUE_PLACE_XY[0], BLUE_PLACE_XY[1], BLUE_PLACE_Z], dtype=float)
BLUE_PLACE_MARKER_SCALE = np.array([
    float(os.environ.get("BLUE_PLACE_SCALE_X", "0.20")),
    float(os.environ.get("BLUE_PLACE_SCALE_Y", "0.20")),
    float(os.environ.get("BLUE_PLACE_SCALE_Z", "0.001")),
], dtype=float)
BLUE_PLACE_YAW_DEG = float(os.environ.get("BLUE_PLACE_YAW_DEG", "180.0"))

# drop은 "물체 바닥"이 파란 지점보다 3cm 위에 오도록 center z를 계산한다.
DROP_RELEASE_HEIGHT_M = float(os.environ.get("DROP_RELEASE_HEIGHT_M", "0.03"))

# 파란 지점 성공 판정과 post action.
PLACE_SUCCESS_XY_THRESHOLD_M = float(os.environ.get("PLACE_SUCCESS_XY_THRESHOLD_M", "0.08"))
POST_DROP_SETTLE_STEPS = int(os.environ.get("POST_DROP_SETTLE_STEPS", "45"))
POP_DELAY_SEC = float(os.environ.get("POP_DELAY_SEC", "3.0"))
BETWEEN_ASSET_STEPS = int(os.environ.get("BETWEEN_ASSET_STEPS", "30"))
MAX_RETRIES_PER_ASSET = int(os.environ.get("MAX_RETRIES_PER_ASSET", "1"))

# runtime RemovePrim은 Isaac Sim/PhysX가 불안정할 수 있어 기본값은 soft pop이다.
# soft pop: collision off + rigid body off + invisible + inactive 위치 이동.
# 꼭 prim을 지우고 싶을 때만 POP_REMOVE_PRIM=1로 실행한다.
POP_REMOVE_PRIM = os.environ.get("POP_REMOVE_PRIM", "0").lower() in ("1", "true", "yes")
INACTIVE_ASSET_BASE_POS = np.array([2.0, 2.0, -1.0], dtype=float)
INACTIVE_ASSET_SPACING_M = 0.25

# retry까지 실패했을 때 다음 에셋으로 넘어갈지 여부.
SKIP_FAILED_ASSET_AFTER_RETRY = os.environ.get("SKIP_FAILED_ASSET_AFTER_RETRY", "1").lower() in ("1", "true", "yes")


# ============================================================
# Utilities
# ============================================================
def _normalize_asset_name(name: str) -> str:
    key = "".join(ch for ch in str(name).lower() if ch.isalnum())
    aliases = {
        "box": "Box",
        "mug": "Mug",
        "teddybear": "Teddy_Bear",
        "bear": "Teddy_Bear",
        "toytruck": "ToyTruck",
        "truck": "ToyTruck",
    }
    if key not in aliases:
        raise RuntimeError(f"Unknown asset name: {name}. Use Box, Mug, Teddy_bear, toytruck.")
    return aliases[key]


def _parse_asset_sequence(sequence_text: str) -> list[str]:
    items = [item.strip() for item in sequence_text.split(",") if item.strip()]
    if not items:
        raise RuntimeError("ASSET_SEQUENCE is empty.")
    return [_normalize_asset_name(item) for item in items]


ASSET_SEQUENCE = _parse_asset_sequence(ASSET_SEQUENCE_ENV)


def _safe_suffix(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(text))


def _np3(v):
    return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=float)


def _quat_wxyz_np(q):
    imag = q.GetImaginary()
    return np.array([float(q.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])], dtype=float)


def _authored(attr):
    if attr is None or not attr.IsValid():
        return None
    if not attr.HasAuthoredValueOpinion():
        return None
    return attr.Get()


def _is_ok_omni_client_result(result) -> bool:
    return "OK" in str(result).upper()


def _join_url(folder_url: str, file_name: str) -> str:
    return folder_url.rstrip("/") + "/" + file_name.lstrip("/")


def _format_np(arr, precision=4):
    return np.array2string(np.asarray(arr), precision=precision, suppress_small=True)


def yaw_quat_wxyz(deg: float) -> np.ndarray:
    half = np.deg2rad(float(deg)) * 0.5
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=float)


def find_prim_path_by_name(root_path: str, name: str):
    stage = omni.usd.get_context().get_stage()
    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim.IsValid():
        return None

    for prim in Usd.PrimRange(root_prim):
        if prim.GetName() == name:
            return str(prim.GetPath())

    return None


def initialize_robot(robot, world):
    robot.initialize()
    robot.gripper.initialize(
        physics_sim_view=world.physics_sim_view,
        articulation_apply_action_func=robot.apply_action,
        get_joint_positions_func=robot.get_joint_positions,
        set_joint_positions_func=robot.set_joint_positions,
        dof_names=robot.dof_names,
    )
    configure_gripper_open_10cm(robot)
    robot.set_joint_positions(np.zeros(robot.num_dof))


def configure_gripper_open_10cm(robot):
    """gripper open target을 10cm open 상태로 고정한다.

    현재 모델에서는 joint=0.0이 10cm 최대 open 상태로 사용된다.
    실제 joint calibration이 다르면 GRIPPER_OPEN_JOINT_AT_10CM 환경변수로 조정한다.
    """
    open_positions = np.array(GRIPPER_OPEN, dtype=float)

    try:
        robot.gripper.joint_opened_positions = open_positions
    except Exception:
        pass

    try:
        if hasattr(robot.gripper, "_joint_opened_positions"):
            robot.gripper._joint_opened_positions = open_positions
    except Exception:
        pass

    return open_positions


def open_gripper(robot, verbose: bool = False):
    try:
        open_positions = configure_gripper_open_10cm(robot)
        robot.gripper.set_joint_positions(open_positions)
        if verbose:
            print(
                f"  [GRIPPER OPEN] force open to 10cm target, "
                f"joint={_format_np(open_positions)}"
            )
    except Exception as exc:
        print(f"  [WARN] gripper open command skipped: {exc}")


def force_open_gripper_for_release(robot, world=None, steps: int = 0, verbose: bool = False):
    """release 시점에 gripper가 덜 열리는 문제를 막기 위해 open command를 여러 step 유지한다."""
    if not RELEASE_FORCE_OPEN_GRIPPER:
        return
    open_gripper(robot, verbose=verbose)
    if world is not None and steps > 0:
        for _ in range(int(steps)):
            open_gripper(robot, verbose=False)
            world.step(render=True)


def compute_safe_gripper_close_joint(jaw_width_m: float | None) -> float:
    """Object bbox width에 맞춰 gripper closed joint target을 계산한다.

    GRIPPER_OPEN=0, GRIPPER_CLOSE=0.5 구조에서는 값이 클수록 더 닫힌다.
    따라서 100 mm에 가까운 큰 물체는 낮은 close value를 사용하고,
    작은 물체일수록 더 크게 닫는다.
    """
    if jaw_width_m is None or not np.isfinite(float(jaw_width_m)):
        return float(GRIPPER_CLOSE[0])

    # contact margin만큼만 추가로 닫고, object를 지나치게 누르지 않는다.
    effective_width = max(0.0, float(jaw_width_m) - GRIPPER_CONTACT_MARGIN_M)
    effective_width = min(effective_width, max(1e-6, GRIPPER_MAX_WIDTH_M))
    ratio_closed = 1.0 - effective_width / max(1e-6, GRIPPER_MAX_WIDTH_M)
    close_value = GRIPPER_CLOSE_AT_MAX_WIDTH + ratio_closed * (GRIPPER_CLOSE_AT_ZERO_WIDTH - GRIPPER_CLOSE_AT_MAX_WIDTH)
    return float(np.clip(close_value, GRIPPER_CLOSE_MIN, GRIPPER_CLOSE_MAX))


def apply_safe_gripper_close(robot, jaw_width_m: float | None, asset_name: str = "") -> float:
    """현재 asset 크기에 맞춰 gripper.joint_closed_positions를 갱신한다."""
    if not SAFE_GRIPPER_CLOSE_ENABLED:
        return float(GRIPPER_CLOSE[0])

    close_value = compute_safe_gripper_close_joint(jaw_width_m)
    close_positions = np.array([close_value, close_value], dtype=float)

    try:
        robot.gripper.joint_closed_positions = close_positions
    except Exception:
        pass

    try:
        # controller가 같은 gripper object를 참조하므로 보통 이것만으로 충분하지만,
        # Isaac Sim 버전에 따라 내부 field가 분리되는 경우를 대비해 가능한 속성을 갱신한다.
        if hasattr(robot.gripper, "_joint_closed_positions"):
            robot.gripper._joint_closed_positions = close_positions
    except Exception:
        pass

    if asset_name:
        print(
            f"  [GRIPPER CLOSE] asset={asset_name}, "
            f"jaw={0.0 if jaw_width_m is None else jaw_width_m * 1000.0:.1f} mm, "
            f"closed_joint={close_value:.3f}"
        )
    return close_value


def _stage_remove_prim(prim_path: str):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if prim.IsValid():
        stage.RemovePrim(Sdf.Path(prim_path))
        for _ in range(3):
            simulation_app.update()
        return True
    return False


def _deactivate_or_hide_prim(prim_path: str) -> bool:
    """Hide/disable a prim even when it came from a referenced USD layer."""
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False
    try:
        set_asset_collisions_enabled(prim_path, False)
    except Exception:
        pass
    try:
        set_asset_rigid_body_enabled(prim_path, False)
    except Exception:
        pass
    try:
        UsdGeom.Imageable(prim).MakeInvisible()
    except Exception:
        pass
    try:
        prim.SetActive(False)
    except Exception:
        pass
    return True


def cleanup_old_scene_artifacts():
    """m0609_camera.usd 또는 이전 테스트 코드에서 남는 빨간 cube/old target을 제거한다."""
    if not CLEANUP_OLD_SCENE_ARTIFACTS:
        return

    stage = omni.usd.get_context().get_stage()
    removed = []
    disabled = []

    # 먼저 정확한 known path를 제거/비활성화한다.
    for prim_path in OLD_SCENE_ARTIFACT_PATHS:
        if _stage_remove_prim(prim_path):
            removed.append(prim_path)
        elif _deactivate_or_hide_prim(prim_path):
            disabled.append(prim_path)

    # 이름 기반으로 한 번 더 청소한다. 단, 현재 sequence root나 blue marker는 건드리지 않는다.
    world = stage.GetPrimAtPath("/World")
    if world.IsValid():
        for prim in list(Usd.PrimRange(world)):
            path = str(prim.GetPath())
            name = prim.GetName().lower()
            if path.startswith(SEQUENCE_ROOT_PATH):
                continue
            if path in (
                "/World/blue_place_marker",
                AMR_BASE_PRIM_PATH,
                SPAWN_SUPPORT_PRIM_PATH,
                BLUE_PLACE_SUPPORT_PRIM_PATH,
            ):
                continue
            if name in ("red_block", "target_cube", "green_place_marker"):
                if _stage_remove_prim(path):
                    removed.append(path)
                elif _deactivate_or_hide_prim(path):
                    disabled.append(path)

    if removed or disabled:
        print("  [CLEANUP] old artifacts:")
        for path in removed:
            print(f"    - removed:  {path}")
        for path in disabled:
            print(f"    - disabled: {path}")

def set_robot_root_height(robot_prim_path: str, base_z: float):
    """Robot root prim을 AMR top z로 올린다. 기존 x/y translate가 있으면 보존한다."""
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(robot_prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Robot prim not found for height update: {robot_prim_path}")

    xformable = UsdGeom.Xformable(prim)
    translate_value = Gf.Vec3d(0.0, 0.0, float(base_z))

    # 기존 translate op가 있으면 x/y를 보존하고 z만 변경한다.
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            current = op.Get()
            if current is not None:
                translate_value = Gf.Vec3d(float(current[0]), float(current[1]), float(base_z))
            op.Set(translate_value)
            for _ in range(5):
                simulation_app.update()
            print(f"  [ROBOT Z] {robot_prim_path} translate -> {translate_value}")
            return

    # translate op가 없으면 새로 추가한다.
    xformable.AddTranslateOp().Set(translate_value)
    for _ in range(5):
        simulation_app.update()
    print(f"  [ROBOT Z] {robot_prim_path} translate -> {translate_value}")


def apply_static_collision_to_prim(prim_path: str, enabled: bool = True):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False
    if not prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(bool(enabled))
    return True


# ============================================================
# Asset information / grip planner
# ============================================================
@dataclass
class AssetRuntimeInfo:
    prim_path: str
    asset_name: str
    world_position: np.ndarray
    world_orientation_wxyz: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    bbox_center: np.ndarray
    bbox_size: np.ndarray
    mass: float | None
    com_world: np.ndarray
    has_rigid_body_api: bool
    has_mass_api: bool
    collider_paths: list[str]


@dataclass
class GripPlan:
    valid: bool
    reason: str
    pick_position: np.ndarray
    grip_axis: str | None
    jaw_width_m: float | None
    info: AssetRuntimeInfo


def resolve_asset_usd_url(asset_name: str) -> str:
    asset_name = _normalize_asset_name(asset_name)

    override = os.environ.get(f"{asset_name.upper()}_ASSET_URL_OVERRIDE", "").strip()
    if not override:
        override = os.environ.get("TARGET_ASSET_URL_OVERRIDE", "").strip()
    if override:
        return override

    if asset_name not in ASSET_FOLDER_BY_NAME:
        raise RuntimeError(f"Unknown asset_name={asset_name}. Use one of {list(ASSET_FOLDER_BY_NAME)}")

    folder_url = ASSET_FOLDER_BY_NAME[asset_name]
    preferred = ASSET_PREFERRED_USD_BY_NAME.get(asset_name, [])

    try:
        result, entries = omni.client.list(folder_url)
        if _is_ok_omni_client_result(result):
            usd_files = []
            for entry in entries:
                name = (
                    getattr(entry, "relative_path", None)
                    or getattr(entry, "path", None)
                    or getattr(entry, "name", None)
                    or str(entry)
                )
                name = str(name).split("/")[-1]
                if name.lower().endswith((".usd", ".usda", ".usdc")):
                    usd_files.append(name)

            for name in preferred:
                if name in usd_files:
                    return _join_url(folder_url, name)

            if usd_files:
                return _join_url(folder_url, sorted(usd_files)[0])

            print(f"  [WARN] USD file not found by omni.client.list(): {folder_url}")
        else:
            print(f"  [WARN] omni.client.list failed: {folder_url} / result={result}")
    except Exception as exc:
        print(f"  [WARN] omni.client.list exception: {folder_url} / {exc}")

    if not preferred:
        raise RuntimeError(f"No USD fallback candidate for asset: {asset_name}")

    fallback_url = _join_url(folder_url, preferred[0])
    print(f"  [WARN] using fallback asset url: {fallback_url}")
    return fallback_url


def _set_root_transform(prim_path: str, position, scale):
    """Set root transform safely for referenced USD assets.

    Some IsaacLab assets already contain xformOp:scale as double3.
    If AddScaleOp() is called with the default float precision, Isaac Sim raises:
      XformOp ... has typeName 'double3' which does not match requested 'PrecisionFloat'
    Therefore we always author translate/scale as double precision.
    """
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Invalid prim path: {prim_path}")

    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()

    pos = Gf.Vec3d(float(position[0]), float(position[1]), float(position[2]))
    scl = Gf.Vec3d(float(scale[0]), float(scale[1]), float(scale[2]))

    try:
        translate_op = xformable.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
        translate_op.Set(pos)
        scale_op = xformable.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble)
        scale_op.Set(scl)
    except Exception:
        # Fallback: use a matrix xform so existing xformOp:scale precision cannot conflict.
        xformable.ClearXformOpOrder()
        mat = Gf.Matrix4d(1.0)
        mat.SetScale(scl)
        try:
            mat.SetTranslateOnly(pos)
        except Exception:
            mat.SetTranslate(pos)
        xformable.MakeMatrixXform().Set(mat)


def _compute_world_bbox(prim_path: str):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Invalid prim path for bbox: {prim_path}")

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
        useExtentsHint=True,
    )
    bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
    bbox_min = _np3(bbox.GetMin())
    bbox_max = _np3(bbox.GetMax())
    bbox_size = bbox_max - bbox_min
    return bbox_min, bbox_max, 0.5 * (bbox_min + bbox_max), bbox_size


def _wait_for_valid_bbox(prim_path: str, max_updates: int = 80):
    last = None
    for _ in range(max_updates):
        simulation_app.update()
        bbox_min, bbox_max, bbox_center, bbox_size = _compute_world_bbox(prim_path)
        last = (bbox_min, bbox_max, bbox_center, bbox_size)
        if np.all(np.isfinite(bbox_size)) and np.all(bbox_size > 1e-6):
            return last
        time.sleep(0.01)
    raise RuntimeError(f"Could not compute valid bbox for {prim_path}. Last bbox={last}")


def create_grip_bbox_collision_proxy(root_path: str, asset_name: str) -> str | None:
    """bbox 크기의 invisible solid collider를 root rigid body child로 추가한다.

    Box/Mug처럼 얇거나 hollow mesh인 경우 gripper finger가 시각 mesh를 통과하는
    현상이 생길 수 있다. 이 proxy는 pick 안정성을 우선한 단순 solid collider다.
    """
    if not CREATE_GRIP_BBOX_COLLISION_PROXY:
        return None

    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return None

    proxy_path = f"{root_path}/grip_bbox_collision_proxy"
    _stage_remove_prim(proxy_path)

    bbox_min, bbox_max, _, _ = _compute_world_bbox(root_path)
    corners = []
    for x in (bbox_min[0], bbox_max[0]):
        for y in (bbox_min[1], bbox_max[1]):
            for z in (bbox_min[2], bbox_max[2]):
                corners.append(Gf.Vec3d(float(x), float(y), float(z)))

    root_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(root)
    inv = root_world.GetInverse()
    local_corners = np.array([_np3(inv.Transform(c)) for c in corners], dtype=float)
    local_min = local_corners.min(axis=0)
    local_max = local_corners.max(axis=0)
    local_center = 0.5 * (local_min + local_max)
    local_size = np.maximum(local_max - local_min - 2.0 * GRIP_BBOX_PROXY_SHRINK_M, 1e-4)

    cube = UsdGeom.Cube.Define(stage, proxy_path)
    cube.GetSizeAttr().Set(1.0)
    proxy_prim = cube.GetPrim()

    xform = UsdGeom.Xformable(proxy_prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(float(local_center[0]), float(local_center[1]), float(local_center[2]))
    )
    xform.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(float(local_size[0]), float(local_size[1]), float(local_size[2]))
    )

    if not proxy_prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI.Apply(proxy_prim)
    UsdPhysics.CollisionAPI(proxy_prim).CreateCollisionEnabledAttr(True)

    try:
        UsdGeom.Imageable(proxy_prim).MakeInvisible()
    except Exception:
        pass

    print(
        f"  [COLLISION PROXY] {asset_name}: path={proxy_path}, "
        f"local_size={_format_np(local_size)}"
    )
    return proxy_path


def get_asset_runtime_info(prim_path: str, asset_name: str) -> AssetRuntimeInfo:
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Invalid target prim: {prim_path}")

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    world_mat = xform_cache.GetLocalToWorldTransform(prim)
    world_position = _np3(world_mat.ExtractTranslation())
    world_orientation = _quat_wxyz_np(world_mat.ExtractRotationQuat())

    bbox_min, bbox_max, bbox_center, bbox_size = _compute_world_bbox(prim_path)

    collider_paths = []
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            collider_paths.append(str(child.GetPath()))

    mass = None
    com_world = bbox_center.copy()
    has_mass_api = prim.HasAPI(UsdPhysics.MassAPI)

    if has_mass_api:
        mass_api = UsdPhysics.MassAPI(prim)
        mass_value = _authored(mass_api.GetMassAttr())
        if mass_value is not None:
            mass = float(mass_value)

        com_local = _authored(mass_api.GetCenterOfMassAttr())
        if com_local is not None:
            com_local = Gf.Vec3d(float(com_local[0]), float(com_local[1]), float(com_local[2]))
            com_world = _np3(world_mat.Transform(com_local))

    return AssetRuntimeInfo(
        prim_path=prim_path,
        asset_name=asset_name,
        world_position=world_position,
        world_orientation_wxyz=world_orientation,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        bbox_center=bbox_center,
        bbox_size=bbox_size,
        mass=mass,
        com_world=com_world,
        has_rigid_body_api=prim.HasAPI(UsdPhysics.RigidBodyAPI),
        has_mass_api=has_mass_api,
        collider_paths=collider_paths,
    )


def _unique_geom_name(prim_path: str, asset_name: str) -> str:
    text = _safe_suffix(prim_path).strip("_")
    return f"geom_{_safe_suffix(asset_name)}_{text[-80:]}"


def _apply_asset_physics(root_path: str, asset_name: str, mass_kg: float, physics_material=None):
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError(f"Invalid root path for physics: {root_path}")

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
    mass_api.CreateMassAttr(float(mass_kg))

    bbox_min, bbox_max, bbox_center, bbox_size = _compute_world_bbox(root_path)
    world_mat = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(root)
    local_com = world_mat.GetInverse().Transform(
        Gf.Vec3d(float(bbox_center[0]), float(bbox_center[1]), float(bbox_center[2]))
    )
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(float(local_com[0]), float(local_com[1]), float(local_com[2])))

    collider_count = 0
    for prim in Usd.PrimRange(root):
        if str(prim.GetPath()) == root_path:
            continue

        prim_type = prim.GetTypeName()
        if prim_type not in ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule"):
            continue

        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(True)

        if prim_type == "Mesh":
            try:
                mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(prim)
                mesh_collision_api.CreateApproximationAttr().Set("convexHull")
            except Exception as exc:
                print(f"  [WARN] MeshCollisionAPI failed on {prim.GetPath()}: {exc}")

        if physics_material is not None:
            try:
                SingleGeometryPrim(
                    prim_path=str(prim.GetPath()),
                    name=_unique_geom_name(str(prim.GetPath()), asset_name),
                ).apply_physics_material(physics_material)
            except Exception as exc:
                print(f"  [WARN] material apply skipped: {prim.GetPath()} / {exc}")

        collider_count += 1

    if collider_count == 0:
        print("  [WARN] No mesh child collider found. Target may not collide correctly.")

    return collider_count


def _zero_target_velocity(root_path: str):
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid() or not root.HasAPI(UsdPhysics.RigidBodyAPI):
        return
    rb_api = UsdPhysics.RigidBodyAPI(root)
    rb_api.CreateVelocityAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    rb_api.CreateAngularVelocityAttr(Gf.Vec3f(0.0, 0.0, 0.0))


def set_asset_visible(root_path: str, visible: bool):
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return
    try:
        imageable = UsdGeom.Imageable(root)
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()
    except Exception as exc:
        print(f"  [WARN] visibility set skipped: {root_path} / {exc}")


def set_asset_collisions_enabled(root_path: str, enabled: bool):
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return 0
    count = 0
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            api = UsdPhysics.CollisionAPI(prim)
            attr = api.GetCollisionEnabledAttr()
            if not attr or not attr.IsValid():
                attr = api.CreateCollisionEnabledAttr()
            attr.Set(bool(enabled))
            count += 1
    return count


def set_asset_rigid_body_enabled(root_path: str, enabled: bool):
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid() or not root.HasAPI(UsdPhysics.RigidBodyAPI):
        return False
    api = UsdPhysics.RigidBodyAPI(root)
    attr = api.GetRigidBodyEnabledAttr()
    if not attr or not attr.IsValid():
        attr = api.CreateRigidBodyEnabledAttr()
    attr.Set(bool(enabled))
    kin_attr = api.GetKinematicEnabledAttr()
    if not kin_attr or not kin_attr.IsValid():
        kin_attr = api.CreateKinematicEnabledAttr()
    kin_attr.Set(False)
    return True


def inactive_asset_position(index: int, attempt: int) -> np.ndarray:
    pos = INACTIVE_ASSET_BASE_POS.copy()
    pos[0] += float(index) * INACTIVE_ASSET_SPACING_M
    pos[1] += float(attempt) * INACTIVE_ASSET_SPACING_M
    return pos


def move_asset_to_inactive_pose(root_path: str, index: int, attempt: int, scale: np.ndarray):
    pos = inactive_asset_position(index, attempt)
    _set_root_transform(root_path, pos, scale)
    for _ in range(3):
        simulation_app.update()
    _zero_target_velocity(root_path)
    return pos


def spawn_target_asset(asset_name: str, prim_path: str, spawn_pos: np.ndarray, base_scale: np.ndarray, mass_kg: float, physics_material=None):
    asset_name = _normalize_asset_name(asset_name)

    stage = omni.usd.get_context().get_stage()
    parent_path = str(Sdf.Path(prim_path).GetParentPath())
    if not stage.GetPrimAtPath(parent_path).IsValid():
        UsdGeom.Xform.Define(stage, parent_path)

    _stage_remove_prim(prim_path)

    asset_url = resolve_asset_usd_url(asset_name)
    prim = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
    prim.GetReferences().AddReference(asset_url)

    final_pos = np.array(spawn_pos, dtype=float)
    final_scale = np.array(base_scale, dtype=float)

    _set_root_transform(prim_path, final_pos, final_scale)
    _wait_for_valid_bbox(prim_path)
    info = get_asset_runtime_info(prim_path, asset_name)

    if AUTO_SCALE_TO_GRIPPER:
        xy_max = float(max(info.bbox_size[0], info.bbox_size[1]))
        if xy_max > 1e-6 and xy_max > AUTO_SCALE_TARGET_XY_MAX_M:
            scale_factor = AUTO_SCALE_TARGET_XY_MAX_M / xy_max
            final_scale = final_scale * scale_factor
            print(
                f"  [AUTO SCALE] {asset_name}: xy_max={xy_max * 1000.0:.1f} mm -> "
                f"{AUTO_SCALE_TARGET_XY_MAX_M * 1000.0:.1f} mm, factor={scale_factor:.4f}"
            )
            _set_root_transform(prim_path, final_pos, final_scale)
            _wait_for_valid_bbox(prim_path)
            info = get_asset_runtime_info(prim_path, asset_name)

    # bbox bottom을 spawn support top z에 맞춘다.
    final_pos[2] += float(TARGET_GROUND_Z - info.bbox_min[2])
    _set_root_transform(prim_path, final_pos, final_scale)
    _wait_for_valid_bbox(prim_path)

    # Hollow/open mesh 관통 방지용 bbox collision proxy를 physics 적용 전에 추가한다.
    proxy_path = create_grip_bbox_collision_proxy(prim_path, asset_name)

    collider_count = _apply_asset_physics(
        prim_path,
        asset_name=asset_name,
        mass_kg=mass_kg,
        physics_material=physics_material,
    )
    info = get_asset_runtime_info(prim_path, asset_name)

    # Physics API를 붙인 뒤에도 한 번 더 bbox bottom을 ground z에 맞춘다.
    # 일부 에셋은 root origin/COM이 bbox 중심이 아니어서, root z=0만으로는 바닥을 뚫을 수 있다.
    z_correction = float(TARGET_GROUND_Z - info.bbox_min[2])
    if abs(z_correction) > 1e-5:
        final_pos[2] += z_correction
        _set_root_transform(prim_path, final_pos, final_scale)
        _wait_for_valid_bbox(prim_path)
        info = get_asset_runtime_info(prim_path, asset_name)

    _zero_target_velocity(prim_path)

    print(f"  [OK] asset name      : {asset_name}")
    print(f"  [OK] asset url       : {asset_url}")
    print(f"  [OK] prim path       : {prim_path}")
    print(f"  [OK] final position  : {_format_np(final_pos)}")
    print(f"  [OK] final scale     : {_format_np(final_scale)}")
    print(f"  [OK] bbox size       : {_format_np(info.bbox_size)} m")
    print(f"  [OK] bbox center     : {_format_np(info.bbox_center)}")
    print(f"  [OK] COM world       : {_format_np(info.com_world)}")
    print(f"  [OK] mass            : {info.mass} kg")
    if proxy_path:
        print(f"  [OK] proxy collider  : {proxy_path}")
    print(f"  [OK] colliders       : {collider_count}")

    return prim, asset_url, final_pos, final_scale, info


def plan_grip_from_asset_info(info: AssetRuntimeInfo) -> GripPlan:
    bbox_min = info.bbox_min
    bbox_max = info.bbox_max
    bbox_size = info.bbox_size

    candidates = []
    if GRIPPER_MIN_WIDTH_M <= bbox_size[0] <= GRIPPER_MAX_WIDTH_M:
        candidates.append(("X", float(bbox_size[0])))
    if GRIPPER_MIN_WIDTH_M <= bbox_size[1] <= GRIPPER_MAX_WIDTH_M:
        candidates.append(("Y", float(bbox_size[1])))

    valid = bool(candidates)
    grip_axis = None
    jaw_width_m = None
    reason = "OK"
    if candidates:
        grip_axis, jaw_width_m = min(candidates, key=lambda item: item[1])
    else:
        reason = f"bbox xy size is outside gripper range: {bbox_size[:2]} m"

    com_xy = np.array(info.com_world[:2], dtype=float)
    com_xy = np.clip(com_xy, bbox_min[:2], bbox_max[:2])

    pick_position = np.array([
        float(com_xy[0]),
        float(com_xy[1]),
        float(info.bbox_center[2]),
    ], dtype=float)

    return GripPlan(
        valid=valid,
        reason=reason,
        pick_position=pick_position,
        grip_axis=grip_axis,
        jaw_width_m=jaw_width_m,
        info=info,
    )


def plan_grip_for_target(prim_path: str, asset_name: str) -> GripPlan:
    return plan_grip_from_asset_info(get_asset_runtime_info(prim_path, asset_name))


def compute_drop_position_from_info(info: AssetRuntimeInfo) -> np.ndarray:
    half_height = max(0.0, float(info.bbox_size[2]) * 0.5)
    # blue area 기준으로 물체 바닥이 DROP_RELEASE_HEIGHT_M 만큼 위에 오도록 center z를 계산한다.
    drop_z = float(BLUE_PLACE_Z + half_height + DROP_RELEASE_HEIGHT_M)
    return np.array([float(BLUE_PLACE_XY[0]), float(BLUE_PLACE_XY[1]), drop_z], dtype=float)


def sequence_target_prim_path(index: int, attempt: int, asset_name: str) -> str:
    # 매 spawn마다 unique path를 쓴다.
    # 이전 asset/attempt는 soft pop으로 숨겨두므로 같은 prim path를 재사용하지 않는다.
    # 이렇게 하면 런타임 RemovePrim/AddReference 충돌 가능성을 줄일 수 있다.
    spawn_tag = int(time.time() * 1000) % 1000000000
    return f"{SEQUENCE_ROOT_PATH}/target_{index:02d}_try_{attempt:02d}_{spawn_tag}_{_safe_suffix(asset_name)}"


@dataclass
class ActiveTargetState:
    index: int
    attempt: int
    asset_name: str
    prim_path: str
    asset_url: str
    scale: np.ndarray
    mass_kg: float


# ============================================================
# Task
# ============================================================
class M0609SpawnGripPopSequenceTask(BaseTask):
    def __init__(self, name):
        super().__init__(name=name, offset=None)
        self._asset_sequence = list(ASSET_SEQUENCE)
        self._asset_index = 0
        self._attempt_by_index = {idx: 0 for idx in range(len(self._asset_sequence))}
        self._active_target: ActiveTargetState | None = None
        self._target_material = None
        self._active_goal_pos = BLUE_PLACE_POS.copy()
        self._task_achieved = False

    def set_up_scene(self, scene):
        super().set_up_scene(scene)
        self._load_usd()
        self._discover_links()
        self._setup_physics()
        self._register_robot(scene)
        self._create_scene(scene)
        print("\n  [완료] Spawn -> Grip -> Blue -> 3s Pop sequence 씬 구성 성공!\n")

    def _load_usd(self):
        print("\n" + "=" * 60)
        print("[1.LOAD] 이미 열린 AMR + M0609 USD 사용")
        print("=" * 60)

        stage = omni.usd.get_context().get_stage()

        robot_prim = stage.GetPrimAtPath(ROBOT_PRIM_PATH)
        if not robot_prim.IsValid():
            raise RuntimeError(f"Robot prim not found: {ROBOT_PRIM_PATH}")

        print(f"  [OK] existing scene USD = {USD_PATH}")
        print(f"  [OK] robot prim         = {ROBOT_PRIM_PATH}")
            
    def _discover_links(self):
        print("\n" + "=" * 60)
        print("[2.DISCOVER] 링크 경로 탐색")
        print("=" * 60)

        self._ee_path = find_prim_path_by_name(ROBOT_PRIM_PATH, EE_LINK_NAME)
        if self._ee_path is None:
            raise RuntimeError(f"'{EE_LINK_NAME}' not found under {ROBOT_PRIM_PATH}")

        print(f"  EE ({EE_LINK_NAME}) = {self._ee_path}")
        for joint_name in GRIPPER_JOINTS:
            print(f"  {joint_name:<35} = {find_prim_path_by_name(ROBOT_PRIM_PATH, joint_name)}")

    def _setup_physics(self):
        print("\n" + "=" * 60)
        print("[3.PHYSICS] 로봇 drive 설정")
        print("=" * 60)

        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath(ROBOT_PRIM_PATH)
        if not root.IsValid():
            raise RuntimeError(f"Robot prim not found: {ROBOT_PRIM_PATH}")

        drive_count = 0
        for prim in Usd.PrimRange(root):
            for drive_type in ["angular", "linear"]:
                drive = UsdPhysics.DriveAPI.Get(prim, drive_type)
                if drive:
                    drive.GetStiffnessAttr().Set(DRIVE_STIFFNESS)
                    drive.GetDampingAttr().Set(DRIVE_DAMPING)
                    drive.GetMaxForceAttr().Set(DRIVE_MAX_FORCE)
                    drive_count += 1

        print(f"  [OK] drive updated: {drive_count}")

    def _register_robot(self, scene):
        print("\n" + "=" * 60)
        print("[4.REGISTER] 로봇 등록")
        print("=" * 60)

        gripper = ParallelGripper(
            end_effector_prim_path=self._ee_path,
            joint_prim_names=GRIPPER_JOINTS,
            joint_opened_positions=np.array(GRIPPER_OPEN),
            joint_closed_positions=np.array(GRIPPER_CLOSE),
            action_deltas=np.array(GRIPPER_DELTA),
        )

        self._robot = scene.add(
            SingleManipulator(
                prim_path=ROBOT_PRIM_PATH,
                name="m0609_robot",
                end_effector_prim_path=self._ee_path,
                gripper=gripper,
            )
        )
        print(f"  [OK] SingleManipulator: {ROBOT_PRIM_PATH}")

    def _create_amr_mount_block(self, scene):
        """로봇팔을 받치는 검은 AMR/pedestal block을 만든다."""
        # 기존 marker/block이 남아 있으면 정리한다.
        _stage_remove_prim(AMR_BASE_PRIM_PATH)

        base_z_center = float(AMR_TOP_Z - AMR_BASE_HEIGHT_M * 0.5)
        base_pos = np.array([AMR_BASE_CENTER_X, AMR_BASE_CENTER_Y, base_z_center], dtype=float)
        base_scale = np.array([AMR_BASE_SIZE_X_M, AMR_BASE_SIZE_Y_M, AMR_BASE_HEIGHT_M], dtype=float)
        base_color = np.array([0.01, 0.01, 0.01], dtype=float)

        base_material = PhysicsMaterial(
            prim_path="/World/Physics_Materials/amr_base_material",
            static_friction=max(TARGET_STATIC, 2.0),
            dynamic_friction=max(TARGET_DYNAMIC, 1.5),
            restitution=0.0,
        )

        created = False
        if FixedCuboid is not None:
            try:
                scene.add(
                    FixedCuboid(
                        prim_path=AMR_BASE_PRIM_PATH,
                        name="amr_black_mount_block",
                        position=base_pos,
                        scale=base_scale,
                        color=base_color,
                        physics_material=base_material,
                    )
                )
                created = True
            except Exception as exc:
                print(f"  [WARN] FixedCuboid AMR base failed, fallback to VisualCuboid: {exc}")

        if not created:
            scene.add(
                VisualCuboid(
                    prim_path=AMR_BASE_PRIM_PATH,
                    name="amr_black_mount_block",
                    position=base_pos,
                    scale=base_scale,
                    color=base_color,
                )
            )
            if AMR_BASE_COLLISION:
                apply_static_collision_to_prim(AMR_BASE_PRIM_PATH, AMR_BASE_COLLISION)
                try:
                    SingleGeometryPrim(
                        prim_path=AMR_BASE_PRIM_PATH,
                        name="amr_black_mount_block_geom",
                    ).apply_physics_material(base_material)
                except Exception as exc:
                    print(f"  [WARN] AMR base material apply skipped: {exc}")

        print(f"  [OK] black robot mount @ {base_pos}, size={base_scale}")
        print(f"  [OK] mount top z       = {AMR_TOP_Z:.3f} m / robot base z = {ROBOT_BASE_Z:.3f} m")
        print(f"  [OK] spawn surface z   = {SPAWN_SURFACE_Z:.3f} m")
        print(f"  [OK] mount collision   = {AMR_BASE_COLLISION}")

    def _create_black_support_block(
        self,
        scene,
        prim_path: str,
        name: str,
        center_xy: np.ndarray,
        top_z: float,
        size_xy: np.ndarray,
        height_m: float,
        collision_enabled: bool = True,
    ):
        """고정 black support block을 만든다. top_z를 기준으로 center z를 자동 계산한다."""
        _stage_remove_prim(prim_path)

        height_m = max(float(height_m), 1e-4)
        center_z = float(top_z) - height_m * 0.5
        pos = np.array([float(center_xy[0]), float(center_xy[1]), center_z], dtype=float)
        scale = np.array([float(size_xy[0]), float(size_xy[1]), height_m], dtype=float)
        color = np.array([0.01, 0.01, 0.01], dtype=float)

        material = PhysicsMaterial(
            prim_path=f"/World/Physics_Materials/{_safe_suffix(name)}_material",
            static_friction=max(TARGET_STATIC, 2.0),
            dynamic_friction=max(TARGET_DYNAMIC, 1.5),
            restitution=0.0,
        )

        created = False
        if FixedCuboid is not None:
            try:
                scene.add(
                    FixedCuboid(
                        prim_path=prim_path,
                        name=name,
                        position=pos,
                        scale=scale,
                        color=color,
                        physics_material=material,
                    )
                )
                created = True
            except Exception as exc:
                print(f"  [WARN] FixedCuboid {name} failed, fallback to VisualCuboid: {exc}")

        if not created:
            scene.add(
                VisualCuboid(
                    prim_path=prim_path,
                    name=name,
                    position=pos,
                    scale=scale,
                    color=color,
                )
            )
            if collision_enabled:
                apply_static_collision_to_prim(prim_path, collision_enabled)
                try:
                    SingleGeometryPrim(
                        prim_path=prim_path,
                        name=f"{name}_geom",
                    ).apply_physics_material(material)
                except Exception as exc:
                    print(f"  [WARN] support material apply skipped: {name} / {exc}")

        print(f"  [OK] {name} @ {pos}, size={scale}, top_z={float(top_z):.3f}, collision={collision_enabled}")
        return pos, scale

    def _create_spawn_support_block(self, scene):
        if not SPAWN_SUPPORT_ENABLE:
            print("  [OK] spawn support block disabled")
            return
        self._create_black_support_block(
            scene=scene,
            prim_path=SPAWN_SUPPORT_PRIM_PATH,
            name="object_spawn_black_support_block",
            center_xy=np.array([SPAWN_SUPPORT_CENTER_X, SPAWN_SUPPORT_CENTER_Y], dtype=float),
            top_z=SPAWN_SURFACE_Z,
            size_xy=np.array([SPAWN_SUPPORT_SIZE_X_M, SPAWN_SUPPORT_SIZE_Y_M], dtype=float),
            height_m=SPAWN_SUPPORT_HEIGHT_M,
            collision_enabled=SPAWN_SUPPORT_COLLISION,
        )

    def _create_blue_place_support_block(self, scene):
        if not BLUE_PLACE_SUPPORT_ENABLE:
            print("  [OK] blue place support block disabled")
            return
        # marker 중심 z가 BLUE_PLACE_Z이고 두께가 BLUE_PLACE_MARKER_SCALE[2]이므로
        # support top을 marker bottom에 맞춰 marker가 공중에 떠 보이지 않게 한다.
        support_top_z = float(BLUE_PLACE_Z - BLUE_PLACE_MARKER_SCALE[2] * 0.5)
        self._create_black_support_block(
            scene=scene,
            prim_path=BLUE_PLACE_SUPPORT_PRIM_PATH,
            name="blue_place_black_support_block",
            center_xy=BLUE_PLACE_XY,
            top_z=support_top_z,
            size_xy=np.array([BLUE_PLACE_SUPPORT_SIZE_X_M, BLUE_PLACE_SUPPORT_SIZE_Y_M], dtype=float),
            height_m=BLUE_PLACE_SUPPORT_HEIGHT_M,
            collision_enabled=BLUE_PLACE_SUPPORT_COLLISION,
        )

    def _create_scene(self, scene):
        print("\n" + "=" * 60)
        print("[5.SCENE] robot mount / spawn support / blue support / materials")
        print("=" * 60)

        self._target_material = PhysicsMaterial(
            prim_path="/World/Physics_Materials/target_asset_material",
            static_friction=TARGET_STATIC,
            dynamic_friction=TARGET_DYNAMIC,
            restitution=0.0,
        )

        # 1) 로봇팔 받침대, 2) spawn 지지대, 3) blue place 지지대를 만든다.
        # self._create_amr_mount_block(scene)
        self._create_spawn_support_block(scene)
        self._create_blue_place_support_block(scene)

        _stage_remove_prim("/World/blue_place_marker")
        try:
            scene.add(
                VisualCuboid(
                    prim_path="/World/blue_place_marker",
                    name="blue_place_marker",
                    position=BLUE_PLACE_POS.copy(),
                    orientation=yaw_quat_wxyz(BLUE_PLACE_YAW_DEG),
                    scale=BLUE_PLACE_MARKER_SCALE.copy(),
                    color=np.array([0.0, 0.0, 1.0]),
                )
            )
            print(f"  [OK] blue place marker @ {BLUE_PLACE_POS}, scale={BLUE_PLACE_MARKER_SCALE}, yaw={BLUE_PLACE_YAW_DEG:.1f} deg")
        except TypeError:
            # 일부 Isaac Sim object wrapper가 orientation 인자를 받지 않는 경우 fallback.
            scene.add(
                VisualCuboid(
                    prim_path="/World/blue_place_marker",
                    name="blue_place_marker",
                    position=BLUE_PLACE_POS.copy(),
                    scale=BLUE_PLACE_MARKER_SCALE.copy(),
                    color=np.array([0.0, 0.0, 1.0]),
                )
            )
            print(f"  [OK] blue place marker @ {BLUE_PLACE_POS}, scale={BLUE_PLACE_MARKER_SCALE} / yaw arg unsupported")
        print(f"  [OK] spawn surface z   = {SPAWN_SURFACE_Z:.3f} m")
        print(f"  [OK] blue place z      = {BLUE_PLACE_Z:.3f} m")
        print(f"  [OK] drop release      = object bottom + {DROP_RELEASE_HEIGHT_M * 1000.0:.1f} mm")
        print(f"  [OK] pop delay         = {POP_DELAY_SEC:.1f} sec")
        print(f"  [OK] retry per asset   = {MAX_RETRIES_PER_ASSET}")
        print(f"  [SEQUENCE] {self._asset_sequence}")

        finger_material = PhysicsMaterial(
            prim_path="/World/Physics_Materials/finger_material",
            static_friction=FINGER_STATIC,
            dynamic_friction=FINGER_DYNAMIC,
            restitution=0.0,
        )

        for link_name in ["left_inner_finger", "right_inner_finger"]:
            link_path = find_prim_path_by_name(ROBOT_PRIM_PATH, link_name)
            if link_path:
                try:
                    SingleGeometryPrim(
                        prim_path=link_path,
                        name=f"{link_name}_geom",
                    ).apply_physics_material(finger_material)
                    print(f"  [OK] friction: {link_path}")
                except Exception as exc:
                    print(f"  [WARN] finger material skipped: {link_path} / {exc}")

        stage = omni.usd.get_context().get_stage()
        if not stage.GetPrimAtPath(SEQUENCE_ROOT_PATH).IsValid():
            UsdGeom.Xform.Define(stage, SEQUENCE_ROOT_PATH)

    def _asset_mass(self, asset_name: str) -> float:
        return float(ASSET_MASS_BY_NAME.get(asset_name, 0.08))

    def set_goal_position(self, goal_pos):
        self._active_goal_pos = np.array(goal_pos, dtype=float)

    def reset_runtime_sequence(self):
        # 이전 실행에서 남아 있던 current target은 soft pop 처리한다.
        if self._active_target is not None:
            try:
                self.pop_current_asset(reason="runtime reset")
            except Exception:
                pass
        self._asset_index = 0
        self._attempt_by_index = {idx: 0 for idx in range(len(self._asset_sequence))}
        self._active_target = None
        self._task_achieved = False

    def has_next_asset(self) -> bool:
        return self._asset_index < len(self._asset_sequence)

    def has_current_asset(self) -> bool:
        if self._active_target is None:
            return False
        stage = omni.usd.get_context().get_stage()
        return stage.GetPrimAtPath(self._active_target.prim_path).IsValid()

    def get_active_asset_name(self):
        if self._active_target is None:
            return None
        return self._active_target.asset_name

    def get_active_prim_path(self):
        if self._active_target is None:
            return None
        return self._active_target.prim_path

    def get_asset_index_1based(self):
        return self._asset_index + 1

    def get_asset_count(self):
        return len(self._asset_sequence)

    def get_current_attempt(self):
        if self._active_target is None:
            return 0
        return self._active_target.attempt

    def spawn_current_asset(self) -> bool:
        if not self.has_next_asset():
            return False

        asset_name = self._asset_sequence[self._asset_index]
        attempt = int(self._attempt_by_index.get(self._asset_index, 0))
        prim_path = sequence_target_prim_path(self._asset_index, attempt, asset_name)
        mass_kg = self._asset_mass(asset_name)

        print("\n" + "=" * 60)
        print(f"[SPAWN] target={self._asset_index + 1}/{len(self._asset_sequence)} asset={asset_name} try={attempt + 1}/{MAX_RETRIES_PER_ASSET + 1}")
        print("=" * 60)

        try:
            prim, asset_url, final_pos, final_scale, info = spawn_target_asset(
                asset_name=asset_name,
                prim_path=prim_path,
                spawn_pos=TARGET_SPAWN_POS,
                base_scale=TARGET_ASSET_INITIAL_SCALE,
                mass_kg=mass_kg,
                physics_material=self._target_material,
            )
            self._active_target = ActiveTargetState(
                index=self._asset_index,
                attempt=attempt,
                asset_name=asset_name,
                prim_path=prim_path,
                asset_url=asset_url,
                scale=np.array(final_scale, dtype=float),
                mass_kg=mass_kg,
            )
            # asset bbox 폭 기준으로 gripper closed target을 갱신한다.
            try:
                grip_plan = plan_grip_for_target(prim_path, asset_name)
                apply_safe_gripper_close(self._robot, grip_plan.jaw_width_m, asset_name)
            except Exception as exc:
                print(f"  [WARN] safe gripper close update skipped: {exc}")
            self._task_achieved = False
            return True
        except Exception as exc:
            print(f"  [ERROR] spawn failed: asset={asset_name}, attempt={attempt + 1}, error={exc}")
            traceback.print_exc()
            try:
                _stage_remove_prim(prim_path)
            except Exception:
                pass
            self._active_target = None
            return False

    def pop_current_asset(self, reason=""):
        if self._active_target is None:
            return False
        state = self._active_target
        prim_path = state.prim_path
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            self._active_target = None
            return False

        print(f"  [POP] {state.asset_name} ({prim_path}) reason={reason}")
        try:
            _zero_target_velocity(prim_path)
            set_asset_rigid_body_enabled(prim_path, False)
            set_asset_collisions_enabled(prim_path, False)
            move_asset_to_inactive_pose(prim_path, state.index, state.attempt, state.scale)
            set_asset_visible(prim_path, False)
            for _ in range(5):
                simulation_app.update()
            if POP_REMOVE_PRIM:
                _stage_remove_prim(prim_path)
                print(f"  [POP] removed prim: {prim_path}")
            else:
                print(f"  [POP] soft hidden/off: {prim_path}")
        except Exception as exc:
            print(f"  [WARN] pop failed but sequence will continue: {exc}")
            traceback.print_exc()
        finally:
            self._active_target = None
            self._task_achieved = False
        return True

    def retry_current_asset(self) -> bool:
        if self._active_target is not None:
            index = self._active_target.index
        else:
            index = self._asset_index
        self._attempt_by_index[index] = int(self._attempt_by_index.get(index, 0)) + 1
        return self.spawn_current_asset()

    def advance_to_next_asset(self) -> bool:
        self._asset_index += 1
        self._active_target = None
        self._task_achieved = False

        while self.has_next_asset():
            if self.spawn_current_asset():
                return True
            print("  [SKIP] next asset spawn failed. Move to following asset.")
            self._asset_index += 1

        return False

    def current_asset_place_distance_xy(self) -> float:
        if not self.has_current_asset():
            return float("inf")
        info = get_asset_runtime_info(self._active_target.prim_path, self._active_target.asset_name)
        return float(np.linalg.norm(info.bbox_center[:2] - BLUE_PLACE_POS[:2]))

    def current_asset_at_blue(self) -> tuple[bool, float]:
        dist = self.current_asset_place_distance_xy()
        return dist <= PLACE_SUCCESS_XY_THRESHOLD_M, dist

    def get_observations(self):
        robot_obs = {
            self._robot.name: {
                "joint_positions": self._robot.get_joint_positions(),
            }
        }
        if not self.has_current_asset():
            robot_obs[TARGET_OBJECT_NAME] = {"available": False}
            return robot_obs

        grip_plan = plan_grip_for_target(self._active_target.prim_path, self._active_target.asset_name)
        target_info = grip_plan.info
        robot_obs[TARGET_OBJECT_NAME] = {
            "available": True,
            "asset_name": self._active_target.asset_name,
            "asset_index": self._active_target.index,
            "attempt": self._active_target.attempt,
            "prim_path": self._active_target.prim_path,
            "position": grip_plan.pick_position,
            "bbox_center": target_info.bbox_center,
            "bbox_size": target_info.bbox_size,
            "com_world": target_info.com_world,
            "mass": target_info.mass,
            "goal_position": self._active_goal_pos,
            "drop_position": compute_drop_position_from_info(target_info),
            "grip_valid": grip_plan.valid,
            "grip_reason": grip_plan.reason,
            "grip_axis": grip_plan.grip_axis,
            "jaw_width_m": grip_plan.jaw_width_m,
        }
        return robot_obs

    def pre_step(self, control_index, simulation_time):
        if not self.has_current_asset():
            return
        ok, dist = self.current_asset_at_blue()
        if not self._task_achieved and ok:
            self._task_achieved = True

    def post_reset(self):
        try:
            self._robot.gripper.set_joint_positions(self._robot.gripper.joint_opened_positions)
        except Exception:
            pass
        self._active_goal_pos = BLUE_PLACE_POS.copy()
        self._task_achieved = False


# ╔══════════════════════════════════════════════════════════════╗
# ║  C. Main                                                    ║
# ╚══════════════════════════════════════════════════════════════╝
def _start_or_skip_until_asset_available(task: M0609SpawnGripPopSequenceTask, controller, robot, world) -> bool:
    """현재 index부터 spawn 가능한 asset을 찾는다. 실패한 asset은 다음으로 skip한다."""
    while task.has_next_asset():
        ok = task.spawn_current_asset()
        if ok:
            controller.reset()
            open_gripper(robot)
            for _ in range(BETWEEN_ASSET_STEPS):
                world.step(render=True)
            return True
        print("  [SKIP] spawn failed. Move to next asset.")
        task._asset_index += 1
    return False


def _print_active_plan(task: M0609SpawnGripPopSequenceTask, prefix: str = "ACTIVE"):
    prim_path = task.get_active_prim_path()
    asset_name = task.get_active_asset_name()
    if prim_path is None or asset_name is None:
        print(f"  [{prefix}] no active asset")
        return None
    plan = plan_grip_for_target(prim_path, asset_name)
    drop_pos = compute_drop_position_from_info(plan.info)
    close_value = compute_safe_gripper_close_joint(plan.jaw_width_m)
    jaw_str = "None" if plan.jaw_width_m is None else f"{plan.jaw_width_m * 1000.0:.1f}mm"
    print(
        f"  [{prefix}] {asset_name} "
        f"({task.get_asset_index_1based()}/{task.get_asset_count()}) "
        f"try={task.get_current_attempt() + 1}/{MAX_RETRIES_PER_ASSET + 1} "
        f"pick={_format_np(plan.pick_position)}, "
        f"bbox={_format_np(plan.info.bbox_size)}, "
        f"axis={plan.grip_axis}, jaw={jaw_str}, close_joint={close_value:.3f}, "
        f"com={_format_np(plan.info.com_world)}, "
        f"mass={plan.info.mass}, "
        f"drop={_format_np(drop_pos)}"
    )
    return plan

def open_scene_before_world():
    print("\n" + "=" * 60)
    print("[0.LOAD] AMR + M0609 조립 USD를 World 생성 전에 로드")
    print("=" * 60)

    omni.usd.get_context().open_stage(USD_PATH)

    for _ in range(60):
        simulation_app.update()

    stage = omni.usd.get_context().get_stage()

    robot_prim = stage.GetPrimAtPath(ROBOT_PRIM_PATH)
    if not robot_prim.IsValid():
        raise RuntimeError(f"Robot prim not found: {ROBOT_PRIM_PATH}")

    print(f"  [OK] scene USD  = {USD_PATH}")
    print(f"  [OK] robot prim = {ROBOT_PRIM_PATH}")

def main():
    my_world = None
    try:
        open_scene_before_world()

        my_world = World(stage_units_in_meters=1.0)
        task = M0609SpawnGripPopSequenceTask(name="m0609_spawn_grip_pop_sequence_task")
        my_world.add_task(task)
        my_world.reset()

        robot = my_world.scene.get_object("m0609_robot")
        initialize_robot(robot, my_world)
        open_gripper(robot)

        for _ in range(30):
            my_world.step(render=True)

        print("\n" + "=" * 60)
        print("[C-2] PickPlaceController 생성")
        print("=" * 60)
        print(f"  URDF        = {M0609_URDF_PATH}")
        print(f"  description = {M0609_DESCRIPTION_PATH}")
        print(f"  rmpflow     = {M0609_RMPFLOW_CONFIG_PATH}")
        print(f"  events_dt   = {EVENTS_DT}")
        print(f"  EE frame    = {EE_LINK_NAME}")

        controller = PickPlaceController(
            name="m0609_pick_place_controller",
            gripper=robot.gripper,
            robot_articulation=robot,
            end_effector_initial_height=END_EFFECTOR_INITIAL_HEIGHT,
            events_dt=EVENTS_DT,
            urdf_path=M0609_URDF_PATH,
            robot_description_path=M0609_DESCRIPTION_PATH,
            rmpflow_config_path=M0609_RMPFLOW_CONFIG_PATH,
            end_effector_frame_name=EE_LINK_NAME,
        )
        print("  [OK] Controller 생성 완료")

        ee_pos, _ = robot.end_effector.get_world_pose()
        print("\n" + "=" * 60)
        print("[C-3] 초기 상태")
        print("=" * 60)
        print(f"  EE 초기 위치     = {_format_np(ee_pos)}")
        print(f"  asset sequence   = {ASSET_SEQUENCE}")
        print(f"  spawn position   = {_format_np(TARGET_SPAWN_POS)}")
        print(f"  blue marker      = {_format_np(BLUE_PLACE_POS)}, scale={_format_np(BLUE_PLACE_MARKER_SCALE)}")
        print(f"  spawn surface z  = {SPAWN_SURFACE_Z:.3f} m")
        print(f"  blue place z     = {BLUE_PLACE_Z:.3f} m")
        print(f"  mount top z      = {AMR_TOP_Z:.3f} m")
        print(f"  robot base z     = {ROBOT_BASE_Z:.3f} m")
        print(f"  AMR base path    = {AMR_BASE_PRIM_PATH}")
        print(f"  release height   = {DROP_RELEASE_HEIGHT_M * 1000.0:.1f} mm above object bottom")
        print(f"  pop delay        = {POP_DELAY_SEC:.1f} sec")
        print(f"  max retry        = {MAX_RETRIES_PER_ASSET}")
        print(f"  EE init height   = {END_EFFECTOR_INITIAL_HEIGHT:.3f} m")
        print(f"  EE offset        = {_format_np(EE_OFFSET)}")
        print(f"  soft pop         = {not POP_REMOVE_PRIM}")
        print(f"  grip margin      = {GRIPPER_CONTACT_MARGIN_M * 1000.0:.1f} mm")
        print(f"  open target      = {GRIPPER_OPEN_WIDTH_M * 1000.0:.1f} mm / joint={GRIPPER_OPEN_JOINT_AT_10CM:.3f}")
        print(f"  release open     = {RELEASE_FORCE_OPEN_GRIPPER}, event>={RELEASE_OPEN_EVENT}, hold_steps={RELEASE_OPEN_HOLD_STEPS}")

        print("\n[Spawn -> Grip -> Blue -> 3s Pop sequence 시작]")
        print("Isaac Sim Play 버튼을 누르면 asset을 하나씩 소환하고 처리합니다.\n")

        was_playing = False
        sequence_done = False
        frame_count = 0
        last_debug_log_time = 0.0
        last_grip_log_time = 0.0
        locked_pick_position = None
        locked_drop_position = None
        state = "IDLE"  # IDLE, RUNNING, POP_WAIT, DONE
        pop_start_time = None
        pop_reason = ""
        # Motion gate state: close/lift가 너무 빨리 시작되지 않도록 asset마다 reset한다.
        pick_settle_started_at = None
        pick_settle_done = False
        grip_hold_started_at = None
        grip_hold_done = False

        while simulation_app.is_running():
            try:
                my_world.step(render=True)
                frame_count += 1
                is_playing = my_world.is_playing()

                if is_playing and not was_playing:
                    print("\n" + "=" * 60)
                    print("[RESET] Spawn -> Grip -> Blue -> 3s Pop sequence")
                    print("=" * 60)

                    my_world.reset()
                    # reset 후 referenced USD artifact가 다시 보이는 경우가 있어 한 번 더 청소한다.
                    cleanup_old_scene_artifacts()
                    # set_robot_root_height(ROBOT_PRIM_PATH, ROBOT_BASE_Z)
                    initialize_robot(robot, my_world)
                    open_gripper(robot)
                    controller.reset()
                    task.set_goal_position(BLUE_PLACE_POS)
                    task.reset_runtime_sequence()

                    sequence_done = False
                    state = "IDLE"
                    pop_start_time = None
                    pop_reason = ""
                    locked_pick_position = None
                    locked_drop_position = None
                    pick_settle_started_at = None
                    pick_settle_done = False
                    grip_hold_started_at = None
                    grip_hold_done = False
                    last_debug_log_time = 0.0
                    last_grip_log_time = 0.0

                    if _start_or_skip_until_asset_available(task, controller, robot, my_world):
                        first_plan = _print_active_plan(task, "START")
                        if first_plan is not None:
                            locked_pick_position = first_plan.pick_position.copy()
                            locked_drop_position = compute_drop_position_from_info(first_plan.info).copy()
                            pick_settle_started_at = None
                            pick_settle_done = False
                            grip_hold_started_at = None
                            grip_hold_done = False
                            state = "RUNNING"
                    else:
                        print("[DONE] spawn 가능한 asset이 없습니다.")
                        sequence_done = True
                        state = "DONE"
                        my_world.pause()

                if is_playing and not sequence_done:
                    # 성공 placement 이후 3초 기다렸다가 pop -> next spawn.
                    if state == "POP_WAIT":
                        elapsed = time.time() - float(pop_start_time or time.time())
                        if elapsed >= POP_DELAY_SEC:
                            active_name = task.get_active_asset_name()
                            task.pop_current_asset(reason=pop_reason)

                            # 다음 asset으로 이동.
                            if task.advance_to_next_asset():
                                controller.reset()
                                open_gripper(robot)
                                for _ in range(BETWEEN_ASSET_STEPS):
                                    my_world.step(render=True)
                                plan = _print_active_plan(task, "NEXT")
                                locked_pick_position = None if plan is None else plan.pick_position.copy()
                                locked_drop_position = None if plan is None else compute_drop_position_from_info(plan.info).copy()
                                pick_settle_started_at = None
                                pick_settle_done = False
                                grip_hold_started_at = None
                                grip_hold_done = False
                                state = "RUNNING"
                                pop_start_time = None
                                pop_reason = ""
                            else:
                                print("\n[전체 완료] 모든 asset sequence를 처리했습니다.")
                                sequence_done = True
                                state = "DONE"
                                my_world.pause()
                        else:
                            now = time.time()
                            if now - last_debug_log_time > 0.5:
                                print(
                                    f"  [POP WAIT] asset={task.get_active_asset_name()} "
                                    f"remaining={max(0.0, POP_DELAY_SEC - elapsed):.1f}s"
                                )
                                last_debug_log_time = now
                        was_playing = is_playing
                        continue

                    if state != "RUNNING":
                        was_playing = is_playing
                        continue

                    event = controller.get_current_event()
                    obs = task.get_observations()
                    target_obs = obs[TARGET_OBJECT_NAME]
                    current_joints = obs["m0609_robot"]["joint_positions"]

                    if not target_obs.get("available", False):
                        now = time.time()
                        if now - last_debug_log_time > 1.0:
                            print("  [WAIT] current target asset is not available")
                            last_debug_log_time = now
                        was_playing = is_playing
                        continue

                    grip_valid = bool(target_obs["grip_valid"])
                    # grip 가능 여부는 접근/하강 초기(event 0~1)에만 검사한다.
                    # event 2 이후에는 물체가 들어올려지거나 기울면서 world AABB가 커져
                    # 실제 그립은 성공했는데도 bbox가 100 mm를 살짝 넘는 false fail이 발생할 수 있다.
                    if not grip_valid and event <= 1:
                        now = time.time()
                        if now - last_grip_log_time > 1.0:
                            print(f"  [GRIP FAIL] {target_obs['asset_name']} / {target_obs['grip_reason']}")
                            last_grip_log_time = now
                        was_playing = is_playing
                        continue

                    # event 0~1에서는 물체의 현재 중심을 반영하고, close 이후부터는 pick point를 고정한다.
                    # 이렇게 해야 event=4 lift에서 pick target이 물체를 계속 따라 올라가지 않는다.
                    if locked_pick_position is None or event <= 1:
                        locked_pick_position = np.array(target_obs["position"], dtype=float)
                        locked_drop_position = np.array(target_obs["drop_position"], dtype=float)

                    picking_position = locked_pick_position
                    placing_position = locked_drop_position if locked_drop_position is not None else np.array(target_obs["drop_position"], dtype=float)

                    # ------------------------------------------------------------
                    # Motion separation gates
                    # ------------------------------------------------------------
                    # 기존 controller는 event가 넘어가면 바로 gripper close/lift가 실행될 수 있다.
                    # 실제 EE가 아직 하강 중이면 object를 누르며 잡는 현상이 생기므로,
                    # event=2(close) 직전에는 EE가 pick 근처에 도달하고 잠깐 안정화될 때까지
                    # controller.forward()를 호출하지 않는다. 이전 event=1 command가 유지되어
                    # 로봇은 계속 목표점으로 수렴하지만 gripper는 열린 상태를 유지한다.
                    if SEPARATE_DESCENT_AND_GRIP and event == 2 and not pick_settle_done:
                        if pick_settle_started_at is None:
                            pick_settle_started_at = time.time()
                            print(
                                f"  [SETTLE BEFORE GRIP] {target_obs['asset_name']} "
                                f"waiting before close; pick={_format_np(picking_position)}"
                            )

                        elapsed = time.time() - pick_settle_started_at
                        ee_pos, _ = robot.end_effector.get_world_pose()
                        expected_ee = picking_position + EE_OFFSET
                        xy_err = float(np.linalg.norm(np.asarray(ee_pos[:2]) - expected_ee[:2]))
                        z_err = float(abs(float(ee_pos[2]) - float(expected_ee[2])))
                        near_pick = (xy_err <= PICK_SETTLE_XY_TOL_M and z_err <= PICK_SETTLE_Z_TOL_M)
                        ready = (elapsed >= PICK_SETTLE_HOLD_SEC and near_pick) or elapsed >= PICK_SETTLE_MAX_WAIT_SEC

                        if not ready:
                            open_gripper(robot)
                            now = time.time()
                            if now - last_debug_log_time > 0.35:
                                print(
                                    f"  [SETTLE BEFORE GRIP] elapsed={elapsed:.2f}s, "
                                    f"xy_err={xy_err * 1000.0:.1f}mm, "
                                    f"z_err={z_err * 1000.0:.1f}mm, "
                                    f"ee={_format_np(ee_pos)}, expected={_format_np(expected_ee)}"
                                )
                                last_debug_log_time = now
                            was_playing = is_playing
                            continue

                        pick_settle_done = True
                        print(
                            f"  [SETTLE DONE] close starts: elapsed={elapsed:.2f}s, "
                            f"xy_err={xy_err * 1000.0:.1f}mm, z_err={z_err * 1000.0:.1f}mm"
                        )

                    # gripper가 닫힌 직후에는 바로 lift로 넘어가지 않고 contact가 안정화되도록 hold한다.
                    if SEPARATE_DESCENT_AND_GRIP and event == 4 and not grip_hold_done:
                        if grip_hold_started_at is None:
                            grip_hold_started_at = time.time()
                            print(f"  [GRIP HOLD] {target_obs['asset_name']} hold closed before lift")

                        elapsed = time.time() - grip_hold_started_at
                        if elapsed < GRIP_SETTLE_HOLD_SEC:
                            now = time.time()
                            if now - last_debug_log_time > 0.35:
                                print(f"  [GRIP HOLD] remaining={max(0.0, GRIP_SETTLE_HOLD_SEC - elapsed):.2f}s")
                                last_debug_log_time = now
                            was_playing = is_playing
                            continue

                        grip_hold_done = True
                        print("  [GRIP HOLD DONE] lift starts")

                    actions = controller.forward(
                        picking_position=picking_position,
                        placing_position=placing_position,
                        current_joint_positions=current_joints,
                        end_effector_offset=EE_OFFSET,
                    )
                    robot.apply_action(actions)

                    # Drop/release 구간에서는 controller 명령 뒤에 한 번 더 10cm open 명령을 덮어써서,
                    # gripper가 덜 벌어진 상태로 asset을 잡고 있는 문제를 줄인다.
                    if RELEASE_FORCE_OPEN_GRIPPER and event >= RELEASE_OPEN_EVENT:
                        open_gripper(robot, verbose=False)

                    if controller.is_done():
                        active_name = task.get_active_asset_name()
                        active_attempt = task.get_current_attempt()
                        print(f"\n[DROP DONE] {active_name} controller done. Checking blue place...")
                        print(
                            f"  [DROP] target center={_format_np(placing_position)} / "
                            f"object bottom release +{DROP_RELEASE_HEIGHT_M * 1000.0:.1f} mm above blue area"
                        )

                        if RELEASE_FORCE_OPEN_GRIPPER:
                            print(
                                f"  [RELEASE OPEN] hold 10cm open for {RELEASE_OPEN_HOLD_STEPS} steps"
                            )
                            force_open_gripper_for_release(
                                robot,
                                world=my_world,
                                steps=RELEASE_OPEN_HOLD_STEPS,
                                verbose=True,
                            )

                        for _ in range(POST_DROP_SETTLE_STEPS):
                            if RELEASE_FORCE_OPEN_GRIPPER:
                                open_gripper(robot, verbose=False)
                            my_world.step(render=True)

                        place_ok, place_dist = task.current_asset_at_blue()
                        print(
                            f"  [PLACE CHECK] asset={active_name}, "
                            f"xy_distance_to_blue={place_dist * 1000.0:.1f} mm, "
                            f"threshold={PLACE_SUCCESS_XY_THRESHOLD_M * 1000.0:.1f} mm, "
                            f"ok={place_ok}, try={active_attempt + 1}/{MAX_RETRIES_PER_ASSET + 1}"
                        )

                        if place_ok:
                            print(f"  [SUCCESS] {active_name} placed. Pop after {POP_DELAY_SEC:.1f} sec.")
                            state = "POP_WAIT"
                            pop_start_time = time.time()
                            pop_reason = "blue place success"
                        else:
                            if active_attempt < MAX_RETRIES_PER_ASSET:
                                print(f"  [RETRY] {active_name} failed. Respawn once and retry.")
                                task.pop_current_asset(reason="place check failed before retry")
                                spawned = task.retry_current_asset()
                                if spawned:
                                    controller.reset()
                                    open_gripper(robot)
                                    for _ in range(BETWEEN_ASSET_STEPS):
                                        my_world.step(render=True)
                                    plan = _print_active_plan(task, "RETRY")
                                    locked_pick_position = None if plan is None else plan.pick_position.copy()
                                    locked_drop_position = None if plan is None else compute_drop_position_from_info(plan.info).copy()
                                    pick_settle_started_at = None
                                    pick_settle_done = False
                                    grip_hold_started_at = None
                                    grip_hold_done = False
                                    state = "RUNNING"
                                else:
                                    print(f"  [SKIP] retry spawn failed for {active_name}. Move to next asset.")
                                    if task.advance_to_next_asset():
                                        controller.reset()
                                        open_gripper(robot)
                                        for _ in range(BETWEEN_ASSET_STEPS):
                                            my_world.step(render=True)
                                        plan = _print_active_plan(task, "NEXT")
                                        locked_pick_position = None if plan is None else plan.pick_position.copy()
                                        locked_drop_position = None if plan is None else compute_drop_position_from_info(plan.info).copy()
                                        pick_settle_started_at = None
                                        pick_settle_done = False
                                        grip_hold_started_at = None
                                        grip_hold_done = False
                                        state = "RUNNING"
                                    else:
                                        sequence_done = True
                                        state = "DONE"
                                        my_world.pause()
                            else:
                                print(f"  [FAIL] {active_name} failed after retry. Skip to next asset.")
                                if SKIP_FAILED_ASSET_AFTER_RETRY:
                                    task.pop_current_asset(reason="failed after retry; skip")
                                    if task.advance_to_next_asset():
                                        controller.reset()
                                        open_gripper(robot)
                                        for _ in range(BETWEEN_ASSET_STEPS):
                                            my_world.step(render=True)
                                        plan = _print_active_plan(task, "NEXT")
                                        locked_pick_position = None if plan is None else plan.pick_position.copy()
                                        locked_drop_position = None if plan is None else compute_drop_position_from_info(plan.info).copy()
                                        pick_settle_started_at = None
                                        pick_settle_done = False
                                        grip_hold_started_at = None
                                        grip_hold_done = False
                                        state = "RUNNING"
                                    else:
                                        print("\n[전체 완료] 모든 asset sequence를 처리했습니다.")
                                        sequence_done = True
                                        state = "DONE"
                                        my_world.pause()
                                else:
                                    sequence_done = True
                                    state = "DONE"
                                    my_world.pause()

                    now = time.time()
                    if now - last_debug_log_time > 0.20:
                        ee_pos, _ = robot.end_effector.get_world_pose()
                        bbox_center = target_obs["bbox_center"]
                        bbox_size = target_obs["bbox_size"]
                        jaw = target_obs["jaw_width_m"]
                        jaw_str = "None" if jaw is None else f"{jaw * 1000.0:.1f}mm"
                        close_value = compute_safe_gripper_close_joint(jaw)
                        print(
                            f"  [asset={target_obs['asset_name']} "
                            f"{task.get_asset_index_1based()}/{task.get_asset_count()} "
                            f"try={target_obs['attempt'] + 1}/{MAX_RETRIES_PER_ASSET + 1} "
                            f"event={event}] "
                            f"pick={_format_np(picking_position)} "
                            f"center={_format_np(bbox_center)} "
                            f"bbox={_format_np(bbox_size)} "
                            f"axis={target_obs['grip_axis']} "
                            f"jaw={jaw_str} "
                            f"close={close_value:.3f} "
                            f"drop={_format_np(placing_position)} "
                            f"ee_z={float(ee_pos[2]):.4f}"
                        )
                        last_debug_log_time = now

                was_playing = is_playing

            except Exception as exc:
                print("\n[RUNTIME ERROR] 시뮬레이션 루프에서 예외가 발생했습니다. Isaac Sim은 닫지 않고 pause합니다.")
                print(f"  error: {exc}")
                traceback.print_exc()
                try:
                    my_world.pause()
                except Exception:
                    pass
                sequence_done = True
                state = "DONE"
                was_playing = False

    finally:
        print("시뮬레이션 종료")
        simulation_app.close()


if __name__ == "__main__":
    main()
