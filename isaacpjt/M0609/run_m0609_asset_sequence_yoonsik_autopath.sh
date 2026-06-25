#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Yoonsik PC / Isaac Sim 5.1.0 / M0609 asset pick sequence
# - auto-detect USD/URDF/RMPFlow paths
# ============================================================

export PROJECT_DIR="${PROJECT_DIR:-/home/yoonsik/cobot3_ws/isaacpjt/M0609}"
export ISAACSIM_PATH="${ISAACSIM_PATH:-/home/yoonsik/dev_ws/isaac_sim/isaacsim}"

# 실행할 Python 파일 자동 선택
if [[ -z "${PYTHON_SCRIPT:-}" ]]; then
    if [[ -f "${PROJECT_DIR}/run_pick_asset_grip_openconf_v2_yoonsik.py" ]]; then
        export PYTHON_SCRIPT="run_pick_asset_grip_openconf_v2_yoonsik.py"
    else
        export PYTHON_SCRIPT="6_pick_place_asset_grip_open10cm_v2.py"
    fi
fi

# ROS/Python 외부 환경 제거
unset PYTHONPATH || true
unset AMENT_PREFIX_PATH || true
unset COLCON_PREFIX_PATH || true
unset CMAKE_PREFIX_PATH || true
unset ROS_PACKAGE_PATH || true
unset ROS_ETC_DIR || true
unset ROS_ROOT || true
unset ROS_VERSION || true
unset ROS_PYTHON_VERSION || true
export PYTHONNOUSERSITE=1

# 기본 경로 검사
if [[ ! -x "${ISAACSIM_PATH}/python.sh" ]]; then
    echo "[PATH ERROR] Isaac Sim python.sh not found:"
    echo "  ${ISAACSIM_PATH}/python.sh"
    exit 1
fi

if [[ ! -d "${PROJECT_DIR}" ]]; then
    echo "[PATH ERROR] PROJECT_DIR not found:"
    echo "  ${PROJECT_DIR}"
    exit 1
fi

if [[ ! -f "${PROJECT_DIR}/${PYTHON_SCRIPT}" ]]; then
    echo "[PATH ERROR] Python script not found:"
    echo "  ${PROJECT_DIR}/${PYTHON_SCRIPT}"
    echo
    echo "PROJECT_DIR 안의 .py 파일:"
    find "${PROJECT_DIR}" -maxdepth 1 -type f -name "*.py" -printf "  %f\n" | sort || true
    exit 1
fi

# ------------------------------------------------------------
# Auto-detect required project files
# Python 코드가 환경변수 override를 지원하므로 여기서 실제 경로를 잡아준다.
# ------------------------------------------------------------

_find_first_file() {
    local base="$1"
    shift
    for pattern in "$@"; do
        local found
        found="$(find "$base" -type f -path "$pattern" 2>/dev/null | head -n 1 || true)"
        if [[ -n "$found" ]]; then
            echo "$found"
            return 0
        fi
    done
    return 1
}

# USD: 가장 먼저 정확한 기대 경로, 그 다음 m0609_camera 관련 USD, 마지막으로 m0609 관련 USD
if [[ -z "${M0609_USD_PATH:-}" ]]; then
    if [[ -f "${PROJECT_DIR}/Collected_m0609_camera/m0609_camera.usd" ]]; then
        export M0609_USD_PATH="${PROJECT_DIR}/Collected_m0609_camera/m0609_camera.usd"
    else
        found_usd="$(_find_first_file "${PROJECT_DIR}" \
            "*/Collected_m0609_camera/*m0609*camera*.usd" \
            "*/Collected_m0609_camera/*.usd" \
            "*/*m0609*camera*.usd" \
            "*/*m0609*.usd" \
            "*/m0609_camera.usd" || true)"
        if [[ -n "${found_usd:-}" ]]; then
            export M0609_USD_PATH="$found_usd"
        fi
    fi
fi

# URDF
if [[ -z "${M0609_URDF_PATH:-}" ]]; then
    if [[ -f "${PROJECT_DIR}/doosan-robot2/urdf/m0609_isaac_sim.urdf" ]]; then
        export M0609_URDF_PATH="${PROJECT_DIR}/doosan-robot2/urdf/m0609_isaac_sim.urdf"
    else
        found_urdf="$(_find_first_file "${PROJECT_DIR}" \
            "*/doosan-robot2/urdf/*m0609*.urdf" \
            "*/*m0609*.urdf" || true)"
        if [[ -n "${found_urdf:-}" ]]; then
            export M0609_URDF_PATH="$found_urdf"
        fi
    fi
fi

# RMPFlow description/config/controller
if [[ -z "${M0609_DESCRIPTION_PATH:-}" ]]; then
    if [[ -f "${PROJECT_DIR}/rmpflow/m0609_description.yaml" ]]; then
        export M0609_DESCRIPTION_PATH="${PROJECT_DIR}/rmpflow/m0609_description.yaml"
    fi
fi

if [[ -z "${M0609_RMPFLOW_CONFIG_PATH:-}" ]]; then
    if [[ -f "${PROJECT_DIR}/rmpflow/m0609_rmpflow_common.yaml" ]]; then
        export M0609_RMPFLOW_CONFIG_PATH="${PROJECT_DIR}/rmpflow/m0609_rmpflow_common.yaml"
    fi
fi

# rmpflow 모듈 경로. Python 코드가 _THIS_DIR/rmpflow을 import하므로 없으면 경고.
if [[ ! -f "${PROJECT_DIR}/rmpflow/m0609_pick_place_controller.py" ]]; then
    echo "[WARN] rmpflow controller not found:"
    echo "  ${PROJECT_DIR}/rmpflow/m0609_pick_place_controller.py"
fi

# 필수 파일 최종 확인
missing=0

if [[ -z "${M0609_USD_PATH:-}" || ! -f "${M0609_USD_PATH}" ]]; then
    echo "[MISSING] M0609 USD file"
    echo "  expected example: ${PROJECT_DIR}/Collected_m0609_camera/m0609_camera.usd"
    echo "  search command: find ${PROJECT_DIR} -type f -name '*.usd'"
    missing=1
fi

if [[ -z "${M0609_URDF_PATH:-}" || ! -f "${M0609_URDF_PATH}" ]]; then
    echo "[MISSING] M0609 URDF file"
    echo "  expected example: ${PROJECT_DIR}/doosan-robot2/urdf/m0609_isaac_sim.urdf"
    echo "  search command: find ${PROJECT_DIR} -type f -name '*.urdf'"
    missing=1
fi

if [[ -n "${M0609_DESCRIPTION_PATH:-}" && ! -f "${M0609_DESCRIPTION_PATH}" ]]; then
    echo "[MISSING] M0609_DESCRIPTION_PATH=${M0609_DESCRIPTION_PATH}"
    missing=1
fi

if [[ -n "${M0609_RMPFLOW_CONFIG_PATH:-}" && ! -f "${M0609_RMPFLOW_CONFIG_PATH}" ]]; then
    echo "[MISSING] M0609_RMPFLOW_CONFIG_PATH=${M0609_RMPFLOW_CONFIG_PATH}"
    missing=1
fi

if [[ "$missing" -ne 0 ]]; then
    echo
    echo "[STOP] 필요한 파일 경로를 못 찾았어."
    echo "먼저 아래 명령 결과로 실제 파일 위치를 확인해줘:"
    echo "  find ${PROJECT_DIR} -type f \\( -name '*.usd' -o -name '*.urdf' -o -name 'm0609_*.yaml' \\)"
    echo
    echo "직접 지정 예:"
    echo "  M0609_USD_PATH=/실제경로/m0609_camera.usd \\"
    echo "  M0609_URDF_PATH=/실제경로/m0609_isaac_sim.urdf \\"
    echo "  ./$(basename "$0")"
    exit 1
fi

# -------------------------------
# Asset sequence
# -------------------------------
export ASSET_SEQUENCE="${ASSET_SEQUENCE:-Box,Mug,Teddy_bear,toytruck}"

# Robot mount
export ROBOT_BASE_Z="${ROBOT_BASE_Z:-0.48}"
export AMR_TOP_Z="${AMR_TOP_Z:-0.48}"
export AMR_BASE_HEIGHT_M="${AMR_BASE_HEIGHT_M:-0.48}"
export AMR_BASE_SIZE_X_M="${AMR_BASE_SIZE_X_M:-0.30}"
export AMR_BASE_SIZE_Y_M="${AMR_BASE_SIZE_Y_M:-0.50}"
export AMR_BASE_CENTER_X="${AMR_BASE_CENTER_X:-0.00}"
export AMR_BASE_CENTER_Y="${AMR_BASE_CENTER_Y:-0.00}"
export AMR_BASE_COLLISION="${AMR_BASE_COLLISION:-1}"

# Spawn support
export SPAWN_SURFACE_Z="${SPAWN_SURFACE_Z:-0.15}"
export OBJECT_GROUND_Z="${OBJECT_GROUND_Z:-$SPAWN_SURFACE_Z}"
export SPAWN_SUPPORT_ENABLE="${SPAWN_SUPPORT_ENABLE:-1}"
export SPAWN_SUPPORT_HEIGHT_M="${SPAWN_SUPPORT_HEIGHT_M:-0.15}"
export SPAWN_SUPPORT_SIZE_X_M="${SPAWN_SUPPORT_SIZE_X_M:-0.30}"
export SPAWN_SUPPORT_SIZE_Y_M="${SPAWN_SUPPORT_SIZE_Y_M:-0.30}"
export SPAWN_SUPPORT_CENTER_X="${SPAWN_SUPPORT_CENTER_X:-0.30}"
export SPAWN_SUPPORT_CENTER_Y="${SPAWN_SUPPORT_CENTER_Y:-0.40}"
export SPAWN_SUPPORT_COLLISION="${SPAWN_SUPPORT_COLLISION:-1}"
export TARGET_SPAWN_X="${TARGET_SPAWN_X:-0.30}"
export TARGET_SPAWN_Y="${TARGET_SPAWN_Y:-0.40}"

# Blue place area
export BLUE_PLACE_X="${BLUE_PLACE_X:--0.50}"
export BLUE_PLACE_Y="${BLUE_PLACE_Y:-0.00}"
export BLUE_PLACE_Z="${BLUE_PLACE_Z:-0.60}"
export BLUE_PLACE_SCALE_X="${BLUE_PLACE_SCALE_X:-0.20}"
export BLUE_PLACE_SCALE_Y="${BLUE_PLACE_SCALE_Y:-0.20}"
export BLUE_PLACE_SCALE_Z="${BLUE_PLACE_SCALE_Z:-0.001}"
export BLUE_PLACE_YAW_DEG="${BLUE_PLACE_YAW_DEG:-180.0}"
export BLUE_PLACE_SUPPORT_ENABLE="${BLUE_PLACE_SUPPORT_ENABLE:-1}"
export BLUE_PLACE_SUPPORT_HEIGHT_M="${BLUE_PLACE_SUPPORT_HEIGHT_M:-0.60}"
export BLUE_PLACE_SUPPORT_SIZE_X_M="${BLUE_PLACE_SUPPORT_SIZE_X_M:-0.30}"
export BLUE_PLACE_SUPPORT_SIZE_Y_M="${BLUE_PLACE_SUPPORT_SIZE_Y_M:-0.30}"
export BLUE_PLACE_SUPPORT_COLLISION="${BLUE_PLACE_SUPPORT_COLLISION:-1}"

# Drop / pop
export DROP_RELEASE_HEIGHT_M="${DROP_RELEASE_HEIGHT_M:-0.03}"
export POP_DELAY_SEC="${POP_DELAY_SEC:-3.0}"
export MAX_RETRIES_PER_ASSET="${MAX_RETRIES_PER_ASSET:-1}"
export PLACE_SUCCESS_XY_THRESHOLD_M="${PLACE_SUCCESS_XY_THRESHOLD_M:-0.08}"
export POP_REMOVE_PRIM="${POP_REMOVE_PRIM:-0}"

# Gripper / collision
export AUTO_SCALE_TARGET_XY_MAX_M="${AUTO_SCALE_TARGET_XY_MAX_M:-0.075}"
export GRIPPER_MAX_WIDTH_M="${GRIPPER_MAX_WIDTH_M:-0.100}"
export SAFE_GRIPPER_CLOSE_ENABLED="${SAFE_GRIPPER_CLOSE_ENABLED:-1}"
export GRIPPER_CONTACT_MARGIN_M="${GRIPPER_CONTACT_MARGIN_M:-0.003}"
export GRIPPER_CLOSE_AT_MAX_WIDTH="${GRIPPER_CLOSE_AT_MAX_WIDTH:-0.12}"
export GRIPPER_CLOSE_AT_ZERO_WIDTH="${GRIPPER_CLOSE_AT_ZERO_WIDTH:-0.50}"
export GRIPPER_OPEN_WIDTH_M="${GRIPPER_OPEN_WIDTH_M:-0.100}"
export GRIPPER_OPEN_JOINT_AT_10CM="${GRIPPER_OPEN_JOINT_AT_10CM:-0.0}"
export RELEASE_FORCE_OPEN_GRIPPER="${RELEASE_FORCE_OPEN_GRIPPER:-1}"
export RELEASE_OPEN_EVENT="${RELEASE_OPEN_EVENT:-7}"
export RELEASE_OPEN_HOLD_STEPS="${RELEASE_OPEN_HOLD_STEPS:-60}"
export CREATE_GRIP_BBOX_COLLISION_PROXY="${CREATE_GRIP_BBOX_COLLISION_PROXY:-1}"
export GRIP_BBOX_PROXY_SHRINK_M="${GRIP_BBOX_PROXY_SHRINK_M:-0.002}"

# Motion
export SEPARATE_DESCENT_AND_GRIP="${SEPARATE_DESCENT_AND_GRIP:-1}"
export PICK_SETTLE_HOLD_SEC="${PICK_SETTLE_HOLD_SEC:-0.35}"
export PICK_SETTLE_MAX_WAIT_SEC="${PICK_SETTLE_MAX_WAIT_SEC:-2.0}"
export PICK_SETTLE_XY_TOL_M="${PICK_SETTLE_XY_TOL_M:-0.035}"
export PICK_SETTLE_Z_TOL_M="${PICK_SETTLE_Z_TOL_M:-0.045}"
export GRIP_SETTLE_HOLD_SEC="${GRIP_SETTLE_HOLD_SEC:-0.45}"
export END_EFFECTOR_INITIAL_HEIGHT="${END_EFFECTOR_INITIAL_HEIGHT:-1.10}"
export EE_OFFSET_Z_M="${EE_OFFSET_Z_M:-0.22}"

export CLEANUP_OLD_SCENE_ARTIFACTS="${CLEANUP_OLD_SCENE_ARTIFACTS:-1}"

cd "${PROJECT_DIR}"

echo "============================================================"
echo "[RUN] M0609 asset pick sequence"
echo "============================================================"
echo "ISAACSIM_PATH              = ${ISAACSIM_PATH}"
echo "PROJECT_DIR                = ${PROJECT_DIR}"
echo "PYTHON_SCRIPT              = ${PYTHON_SCRIPT}"
echo "M0609_USD_PATH             = ${M0609_USD_PATH}"
echo "M0609_URDF_PATH            = ${M0609_URDF_PATH}"
echo "M0609_DESCRIPTION_PATH     = ${M0609_DESCRIPTION_PATH:-<not set>}"
echo "M0609_RMPFLOW_CONFIG_PATH  = ${M0609_RMPFLOW_CONFIG_PATH:-<not set>}"
echo "ASSET_SEQUENCE             = ${ASSET_SEQUENCE}"
echo "Spawn XY/Z                 = (${TARGET_SPAWN_X}, ${TARGET_SPAWN_Y}, ${SPAWN_SURFACE_Z})"
echo "Blue place                 = (${BLUE_PLACE_X}, ${BLUE_PLACE_Y}, ${BLUE_PLACE_Z})"
echo "============================================================"

exec "${ISAACSIM_PATH}/python.sh" "${PROJECT_DIR}/${PYTHON_SCRIPT}"
