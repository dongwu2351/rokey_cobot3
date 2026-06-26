#!/usr/bin/env bash
set -eo pipefail

# ================================
# M0609 Isaac Sim pick/load + ROS2
# ================================
# Files expected in M0609_PROJECT_DIR:
#   - m0609_pick_load_modular_ros.py
#   - m0609_pick_load_ros_file_bridge.py
#   - send_pick_load_command.py

if [[ -n "${ISAACSIM_PATH:-}" ]]; then
  if [[ ! -x "${ISAACSIM_PATH}/python.sh" ]]; then
    echo "[WARN] ISAACSIM_PATH was set but python.sh was not found: ${ISAACSIM_PATH}/python.sh"
    unset ISAACSIM_PATH
  fi
fi

if [[ -z "${ISAACSIM_PATH:-}" ]]; then
  ISAACSIM_CANDIDATES=(
    "$HOME/dev_ws/isaac_sim/isaacsim"
    "$HOME/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64"
    "$HOME/Downloads/isaac-sim-standalone-5.1 (1).0-linux-x86_64"
    "/home/rokey/dev_ws/isaac_sim/isaacsim/_build/linux-x86_64/release"
  )
  for candidate in "${ISAACSIM_CANDIDATES[@]}"; do
    if [[ -x "$candidate/python.sh" ]]; then
      export ISAACSIM_PATH="$candidate"
      break
    fi
  done
fi

if [[ -z "${ISAACSIM_PATH:-}" ]]; then
  echo "[ERROR] Isaac Sim python.sh not found. Checked:" >&2
  printf '  - %s/python.sh\n' "${ISAACSIM_CANDIDATES[@]}" >&2
  echo "Set ISAACSIM_PATH explicitly, for example:" >&2
  echo '  ISAACSIM_PATH="$HOME/dev_ws/isaac_sim/isaacsim" ./run_m0609_pick_load_ros_fixed_v2.sh' >&2
  exit 1
fi
export M0609_PROJECT_DIR=${M0609_PROJECT_DIR:-$HOME/cobot3_ws/isaacpjt/M0609}
export ROS_DISTRO=${ROS_DISTRO:-humble}

# ROS/ament setup scripts may read optional unset variables, so keep nounset off.
if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
  # shellcheck source=/dev/null
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
else
  echo "[WARN] /opt/ros/${ROS_DISTRO}/setup.bash not found. Continuing without sourcing system ROS."
fi

if [[ -f "$HOME/cobot3_ws/install/setup.bash" ]]; then
  # shellcheck source=/dev/null
  source "$HOME/cobot3_ws/install/setup.bash"
fi

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
export RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}

# Pick/load input. These are object-bottom contact points in world coordinates.
export PICK_LOAD_ASSET=${PICK_LOAD_ASSET:-Box}
export PICK_LOAD_START=${PICK_LOAD_START:-"0.30,0.40,0.15"}
export PICK_LOAD_END=${PICK_LOAD_END:-"-0.50,0.00,0.60"}

# ROS command bridge. Set PICK_LOAD_WAIT_FOR_COMMAND=1 if Isaac should wait for a ROS command.
export ENABLE_ROS=${ENABLE_ROS:-1}
export ENABLE_ROS_FILE_BRIDGE=${ENABLE_ROS_FILE_BRIDGE:-$ENABLE_ROS}
export ENABLE_ROS_DIRECT=${ENABLE_ROS_DIRECT:-0}
export PICK_LOAD_WAIT_FOR_COMMAND=${PICK_LOAD_WAIT_FOR_COMMAND:-0}
export ROS_COMMAND_TOPIC=${ROS_COMMAND_TOPIC:-/m0609/pick_load_command}
export ROS_STATUS_TOPIC=${ROS_STATUS_TOPIC:-/m0609/pick_load_status}
export PICK_LOAD_COMMAND_FILE=${PICK_LOAD_COMMAND_FILE:-/tmp/m0609_pick_load_command.json}
export PICK_LOAD_STATUS_FILE=${PICK_LOAD_STATUS_FILE:-/tmp/m0609_pick_load_status.json}

# Original scene/robot settings from your previous script.
export ASSET_SEQUENCE=${ASSET_SEQUENCE:-$PICK_LOAD_ASSET}
export ROBOT_BASE_Z=${ROBOT_BASE_Z:-0.48}
export AMR_TOP_Z=${AMR_TOP_Z:-0.48}
export AMR_BASE_HEIGHT_M=${AMR_BASE_HEIGHT_M:-0.48}
export AMR_BASE_SIZE_X_M=${AMR_BASE_SIZE_X_M:-0.30}
export AMR_BASE_SIZE_Y_M=${AMR_BASE_SIZE_Y_M:-0.50}
export AMR_BASE_CENTER_X=${AMR_BASE_CENTER_X:-0.00}
export AMR_BASE_CENTER_Y=${AMR_BASE_CENTER_Y:-0.00}
export AMR_BASE_COLLISION=${AMR_BASE_COLLISION:-1}

export SPAWN_SURFACE_Z=${SPAWN_SURFACE_Z:-0.15}
export OBJECT_GROUND_Z=${OBJECT_GROUND_Z:-$SPAWN_SURFACE_Z}
export SPAWN_SUPPORT_ENABLE=${SPAWN_SUPPORT_ENABLE:-1}
export SPAWN_SUPPORT_HEIGHT_M=${SPAWN_SUPPORT_HEIGHT_M:-0.15}
export SPAWN_SUPPORT_SIZE_X_M=${SPAWN_SUPPORT_SIZE_X_M:-0.30}
export SPAWN_SUPPORT_SIZE_Y_M=${SPAWN_SUPPORT_SIZE_Y_M:-0.30}
export SPAWN_SUPPORT_CENTER_X=${SPAWN_SUPPORT_CENTER_X:-0.30}
export SPAWN_SUPPORT_CENTER_Y=${SPAWN_SUPPORT_CENTER_Y:-0.40}
export SPAWN_SUPPORT_COLLISION=${SPAWN_SUPPORT_COLLISION:-1}

export TARGET_SPAWN_X=${TARGET_SPAWN_X:-0.30}
export TARGET_SPAWN_Y=${TARGET_SPAWN_Y:-0.40}

export BLUE_PLACE_X=${BLUE_PLACE_X:--0.50}
export BLUE_PLACE_Y=${BLUE_PLACE_Y:-0.00}
export BLUE_PLACE_Z=${BLUE_PLACE_Z:-0.60}
export BLUE_PLACE_SCALE_X=${BLUE_PLACE_SCALE_X:-0.20}
export BLUE_PLACE_SCALE_Y=${BLUE_PLACE_SCALE_Y:-0.20}
export BLUE_PLACE_SCALE_Z=${BLUE_PLACE_SCALE_Z:-0.001}
export BLUE_PLACE_YAW_DEG=${BLUE_PLACE_YAW_DEG:-180.0}

export BLUE_PLACE_SUPPORT_ENABLE=${BLUE_PLACE_SUPPORT_ENABLE:-1}
export BLUE_PLACE_SUPPORT_HEIGHT_M=${BLUE_PLACE_SUPPORT_HEIGHT_M:-0.60}
export BLUE_PLACE_SUPPORT_SIZE_X_M=${BLUE_PLACE_SUPPORT_SIZE_X_M:-0.30}
export BLUE_PLACE_SUPPORT_SIZE_Y_M=${BLUE_PLACE_SUPPORT_SIZE_Y_M:-0.30}
export BLUE_PLACE_SUPPORT_COLLISION=${BLUE_PLACE_SUPPORT_COLLISION:-1}

export DROP_RELEASE_HEIGHT_M=${DROP_RELEASE_HEIGHT_M:-0.03}
export POP_DELAY_SEC=${POP_DELAY_SEC:-3.0}
export MAX_RETRIES_PER_ASSET=${MAX_RETRIES_PER_ASSET:-1}
export PLACE_SUCCESS_XY_THRESHOLD_M=${PLACE_SUCCESS_XY_THRESHOLD_M:-0.08}
export POP_REMOVE_PRIM=${POP_REMOVE_PRIM:-0}

export AUTO_SCALE_TARGET_XY_MAX_M=${AUTO_SCALE_TARGET_XY_MAX_M:-0.075}
export GRIPPER_MAX_WIDTH_M=${GRIPPER_MAX_WIDTH_M:-0.100}
export SAFE_GRIPPER_CLOSE_ENABLED=${SAFE_GRIPPER_CLOSE_ENABLED:-1}
export GRIPPER_CONTACT_MARGIN_M=${GRIPPER_CONTACT_MARGIN_M:-0.003}
export GRIPPER_CLOSE_AT_MAX_WIDTH=${GRIPPER_CLOSE_AT_MAX_WIDTH:-0.12}
export GRIPPER_CLOSE_AT_ZERO_WIDTH=${GRIPPER_CLOSE_AT_ZERO_WIDTH:-0.50}

export GRIPPER_OPEN_WIDTH_M=${GRIPPER_OPEN_WIDTH_M:-0.100}
export GRIPPER_OPEN_JOINT_AT_10CM=${GRIPPER_OPEN_JOINT_AT_10CM:-0.0}
export RELEASE_FORCE_OPEN_GRIPPER=${RELEASE_FORCE_OPEN_GRIPPER:-1}
export RELEASE_OPEN_EVENT=${RELEASE_OPEN_EVENT:-7}
export RELEASE_OPEN_HOLD_STEPS=${RELEASE_OPEN_HOLD_STEPS:-60}

export CREATE_GRIP_BBOX_COLLISION_PROXY=${CREATE_GRIP_BBOX_COLLISION_PROXY:-1}
export GRIP_BBOX_PROXY_SHRINK_M=${GRIP_BBOX_PROXY_SHRINK_M:-0.002}

export SEPARATE_DESCENT_AND_GRIP=${SEPARATE_DESCENT_AND_GRIP:-1}
export PICK_SETTLE_HOLD_SEC=${PICK_SETTLE_HOLD_SEC:-0.35}
export PICK_SETTLE_MAX_WAIT_SEC=${PICK_SETTLE_MAX_WAIT_SEC:-2.0}
export PICK_SETTLE_XY_TOL_M=${PICK_SETTLE_XY_TOL_M:-0.035}
export PICK_SETTLE_Z_TOL_M=${PICK_SETTLE_Z_TOL_M:-0.045}
export GRIP_SETTLE_HOLD_SEC=${GRIP_SETTLE_HOLD_SEC:-0.45}

export END_EFFECTOR_INITIAL_HEIGHT=${END_EFFECTOR_INITIAL_HEIGHT:-1.10}
export EE_OFFSET_Z_M=${EE_OFFSET_Z_M:-0.22}
export CLEANUP_OLD_SCENE_ARTIFACTS=${CLEANUP_OLD_SCENE_ARTIFACTS:-1}

cd "$M0609_PROJECT_DIR"

if [[ ! -x "$ISAACSIM_PATH/python.sh" ]]; then
  echo "[ERROR] Isaac Sim python.sh not found or not executable: $ISAACSIM_PATH/python.sh" >&2
  exit 1
fi

if [[ ! -f "$M0609_PROJECT_DIR/m0609_pick_load_modular_ros.py" ]]; then
  echo "[ERROR] Missing $M0609_PROJECT_DIR/m0609_pick_load_modular_ros.py" >&2
  exit 1
fi

echo "[ENV] ROS_DISTRO=${ROS_DISTRO}, ROS_DOMAIN_ID=${ROS_DOMAIN_ID}, RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION}"
echo "[ENV] python3=$(command -v python3)"
echo "[ENV] ISAACSIM_PATH=${ISAACSIM_PATH}"
echo "[ENV] project=${M0609_PROJECT_DIR}"
echo "[ENV] pick_load asset=${PICK_LOAD_ASSET}, start=${PICK_LOAD_START}, end=${PICK_LOAD_END}"

BRIDGE_PID=""
cleanup() {
  if [[ -n "${BRIDGE_PID}" ]]; then
    kill "${BRIDGE_PID}" 2>/dev/null || true
    wait "${BRIDGE_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ "${ENABLE_ROS_FILE_BRIDGE}" == "1" && "${START_ROS_FILE_BRIDGE:-1}" == "1" ]]; then
  if [[ -f "$M0609_PROJECT_DIR/m0609_pick_load_ros_file_bridge.py" ]]; then
    python3 - <<'PY'
import rclpy
from std_msgs.msg import String
print('[ROS CHECK] rclpy import OK')
PY
    python3 "$M0609_PROJECT_DIR/m0609_pick_load_ros_file_bridge.py" &
    BRIDGE_PID=$!
    echo "[ROS] file bridge started. pid=${BRIDGE_PID}"
  else
    echo "[WARN] ROS file bridge script not found in $M0609_PROJECT_DIR"
  fi
fi

"$ISAACSIM_PATH/python.sh" "$M0609_PROJECT_DIR/m0609_pick_load_modular_ros.py"
