#!/usr/bin/env bash
set -eo pipefail

export ROS_DISTRO=${ROS_DISTRO:-humble}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}
export ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-0}
export RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}

FASTDDS_PROFILE_CANDIDATE="$HOME/IsaacSim-ros_workspaces/humble_ws/fastdds.xml"
if [[ "${RMW_IMPLEMENTATION}" == "rmw_fastrtps_cpp" \
  && -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" \
  && -f "$FASTDDS_PROFILE_CANDIDATE" ]]; then
  export FASTRTPS_DEFAULT_PROFILES_FILE="$FASTDDS_PROFILE_CANDIDATE"
fi

# Isaac Sim path. Keep an explicit ISAACSIM_PATH if the user supplied one,
# otherwise resolve common local install locations for this workstation.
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
    "/home/yoonsik/dev_ws/isaac_sim/isaacsim/"
  )
  for candidate in "${ISAACSIM_CANDIDATES[@]}"; do
    if [[ -x "$candidate/python.sh" ]]; then
      export ISAACSIM_PATH="$candidate"
      break
    fi
  done
fi

if [[ -z "${ISAACSIM_PATH:-}" ]]; then
  echo "[ERROR] Isaac Sim python.sh not found. Checked:"
  printf '  - %s/python.sh\n' "${ISAACSIM_CANDIDATES[@]}"
  echo "Set ISAACSIM_PATH explicitly, for example:"
  echo '  ISAACSIM_PATH="$HOME/dev_ws/isaac_sim/isaacsim" ./run_m0609_pick_load_ros.sh'
  exit 1
fi

# -----------------------------------------------------------------------------
# Scene path resolver
# Do NOT use ${SCENE_USD:-bad_default} then try to fallback, because the first
# non-existing default would keep SCENE_USD set. Resolve explicitly instead.
# -----------------------------------------------------------------------------
if [[ -n "${SCENE_USD:-}" ]]; then
  if [[ -f "$SCENE_USD" ]]; then
    export SCENE_USD
  else
    echo "[WARN] SCENE_USD was set but file does not exist: $SCENE_USD"
    unset SCENE_USD
  fi
fi

if [[ -z "${SCENE_USD:-}" ]]; then
  SCENE_CANDIDATES=(
    "$HOME/cobot3_ws/isaacpjt/M0609/Collected_m0609_camera/integration_cart_two.usd"
    "$HOME/cobot3_ws/isaacpjt/Collected_m0609_camera/integration_cart_two.usd"
    "$HOME/cobot3_ws/isaacpjt/M0609/integration_cart_two.usd"
    "$HOME/Downloads/integration_cart_two.usd"
  )
  for candidate in "${SCENE_CANDIDATES[@]}"; do
    if [[ -f "$candidate" ]]; then
      export SCENE_USD="$candidate"
      break
    fi
  done
fi

if [[ -z "${SCENE_USD:-}" ]]; then
  echo "[ERROR] integration_cart_two.usd not found. Checked:"
  printf '  - %s\n' "${SCENE_CANDIDATES[@]}"
  echo "Set SCENE_USD explicitly, for example:"
  echo '  SCENE_USD="$HOME/cobot3_ws/isaacpjt/Collected_m0609_camera/integration_cart_two.usd" ./run_m0609_pick_load_ros.sh'
  exit 1
fi

# Robot paths for integration_cart_two.usd
export ROBOT_CONTAINER_PRIM_PATH=${ROBOT_CONTAINER_PRIM_PATH:-/World/warehouse_prj2/assemble_finish/m0609_camera/m0609}
export ARTICULATION_ROOT_PRIM_PATH=${ARTICULATION_ROOT_PRIM_PATH:-/World/warehouse_prj2/assemble_finish/m0609_camera/m0609/base_link}
export MANIPULATOR_PRIM_PATH=${MANIPULATOR_PRIM_PATH:-$ARTICULATION_ROOT_PRIM_PATH}
export EE_LINK_NAME=${EE_LINK_NAME:-link_6}
export GRIPPER_JOINTS=${GRIPPER_JOINTS:-finger_joint,right_inner_knuckle_joint}
export ARM_JOINT_NAMES=${ARM_JOINT_NAMES:-joint_1,joint_2,joint_3,joint_4,joint_5,joint_6}
export ARM_JOINT_ALLOW_INFER=${ARM_JOINT_ALLOW_INFER:-0}
export DISABLE_OTHER_ARTICULATIONS=${DISABLE_OTHER_ARTICULATIONS:-1}

# Coordinate-only behavior
export PICK_LOAD_WAIT_FOR_COMMAND=${PICK_LOAD_WAIT_FOR_COMMAND:-1}
export PICK_LOAD_AUTO_PLAY=${PICK_LOAD_AUTO_PLAY:-1}
# Force start/end command coordinates to be interpreted as USD stage WORLD coordinates.
# Do not convert them to robot/base local unless COORD_INPUT_FRAME=robot_local is set explicitly.
export COORD_INPUT_FRAME=${COORD_INPUT_FRAME:-world}
# 0: start/end are object/grasp center points in world. 1: start/end are bottom/contact points in world.
export COORD_INPUT_IS_BOTTOM=${COORD_INPUT_IS_BOTTOM:-0}
export COORD_OBJECT_HEIGHT_M=${COORD_OBJECT_HEIGHT_M:-0.08}
export COORD_DROP_RELEASE_HEIGHT_M=${COORD_DROP_RELEASE_HEIGHT_M:-0.03}
export COORD_PICK_Z_OFFSET_M=${COORD_PICK_Z_OFFSET_M:-0.0}
export COORD_DROP_Z_OFFSET_M=${COORD_DROP_Z_OFFSET_M:-0.0}
export M0609_TARGET_OBJECT_WIDTH_M=${M0609_TARGET_OBJECT_WIDTH_M:-0.075}
export GRIPPER_CLOSE_AT_MAX_WIDTH=${GRIPPER_CLOSE_AT_MAX_WIDTH:-0.12}
export GRIPPER_CLOSE_MIN=${GRIPPER_CLOSE_MIN:-0.08}
# 75mm safe-grip teddy target from 6_pick_place_asset_grip_open10cm_v2.py.
export COORD_ONLY_CLOSED_JOINT=${COORD_ONLY_CLOSED_JOINT:-0.2264}
if [[ -z "${GRIPPER_CONTACT_MARGIN_M:-}" \
  && -z "${GRIPPER_OVERCLOSE_MARGIN_M:-}" \
  && -z "${GRIPPER_CONTACT_MARGIN_MM:-}" \
  && -z "${GRIPPER_OVERCLOSE_MARGIN_MM:-}" ]]; then
  export GRIPPER_CONTACT_MARGIN_M=0.003
fi

# Make the robot arm controller/motion-policy solve in USD WORLD coordinates.
# The start/end command is already world; this syncs RMPFlow's robot base pose to base_link's world pose.
export SYNC_MOTION_POLICY_BASE_TO_WORLD=${SYNC_MOTION_POLICY_BASE_TO_WORLD:-1}
export SYNC_MOTION_POLICY_BASE_EVERY_STEP=${SYNC_MOTION_POLICY_BASE_EVERY_STEP:-1}
export SYNC_MOTION_POLICY_DEBUG=${SYNC_MOTION_POLICY_DEBUG:-1}

# Gripper/release/stability
export GRIPPER_OPEN_JOINT_AT_10CM=${GRIPPER_OPEN_JOINT_AT_10CM:-0.0}
export RELEASE_FORCE_OPEN_GRIPPER=${RELEASE_FORCE_OPEN_GRIPPER:-1}
export RELEASE_OPEN_EVENT=${RELEASE_OPEN_EVENT:-7}
export RELEASE_OPEN_HOLD_STEPS=${RELEASE_OPEN_HOLD_STEPS:-60}
export SEPARATE_DESCENT_AND_GRIP=${SEPARATE_DESCENT_AND_GRIP:-1}
export PICK_SETTLE_HOLD_SEC=${PICK_SETTLE_HOLD_SEC:-0.35}
export PICK_SETTLE_MAX_WAIT_SEC=${PICK_SETTLE_MAX_WAIT_SEC:-2.0}
export PICK_SETTLE_XY_TOL_M=${PICK_SETTLE_XY_TOL_M:-0.035}
export PICK_SETTLE_Z_TOL_M=${PICK_SETTLE_Z_TOL_M:-0.045}
export GRIP_SETTLE_HOLD_SEC=${GRIP_SETTLE_HOLD_SEC:-0.45}

# Match the safe-grip example's teddy/finger contact properties.
export SAFE_GRIP_PHYSICS_ENABLED=${SAFE_GRIP_PHYSICS_ENABLED:-1}
export M0609_TEDDY_TARGET_WIDTH_M=${M0609_TEDDY_TARGET_WIDTH_M:-0.075}
export M0609_TEDDY_PROXY_SHRINK_M=${M0609_TEDDY_PROXY_SHRINK_M:-0.002}
export M0609_TEDDY_PROXY_HEIGHT_M=${M0609_TEDDY_PROXY_HEIGHT_M:-0.075}
export M0609_TEDDY_MASS_KG=${M0609_TEDDY_MASS_KG:-0.06}
export TARGET_STATIC=${TARGET_STATIC:-2.0}
export TARGET_DYNAMIC=${TARGET_DYNAMIC:-1.5}
export FINGER_STATIC=${FINGER_STATIC:-2.5}
export FINGER_DYNAMIC=${FINGER_DYNAMIC:-2.0}
export CONTACT_RESTITUTION=${CONTACT_RESTITUTION:-0.0}

export PICK_LOAD_COMMAND_FILE=${PICK_LOAD_COMMAND_FILE:-/tmp/m0609_pick_load_command.json}
export PICK_LOAD_STATUS_FILE=${PICK_LOAD_STATUS_FILE:-/tmp/m0609_pick_load_status.json}
export ROS_COMMAND_TOPIC=${ROS_COMMAND_TOPIC:-/m0609/pick_load_command}
export ROS_STATUS_TOPIC=${ROS_STATUS_TOPIC:-/m0609/pick_load_status}

cd "$HOME/cobot3_ws/isaacpjt/M0609"

# ROS setup: some ROS setup files reference unset optional variables, so avoid nounset.
set +u
if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
fi
if [[ -f "$HOME/cobot3_ws/install/setup.bash" ]]; then
  source "$HOME/cobot3_ws/install/setup.bash"
fi
set -u

python3 - <<'PY'
import rclpy
print('[ROS CHECK] rclpy import OK')
PY

pkill -f m0609_pick_load_ros_file_bridge.py || true
rm -f "$PICK_LOAD_COMMAND_FILE" "$PICK_LOAD_STATUS_FILE"

python3 m0609_pick_load_ros_file_bridge.py &
BRIDGE_PID=$!
echo "[ROS] file bridge started. pid=${BRIDGE_PID}"

cleanup() {
  if kill -0 "$BRIDGE_PID" >/dev/null 2>&1; then
    kill "$BRIDGE_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

sleep 1

echo "[ENV] SCENE_USD=${SCENE_USD}"
echo "[ENV] ROBOT_CONTAINER_PRIM_PATH=${ROBOT_CONTAINER_PRIM_PATH}"
echo "[ENV] ARTICULATION_ROOT_PRIM_PATH=${ARTICULATION_ROOT_PRIM_PATH}"
echo "[ENV] MANIPULATOR_PRIM_PATH=${MANIPULATOR_PRIM_PATH}"
echo "[ENV] ARM_JOINT_NAMES=${ARM_JOINT_NAMES}"
echo "[ENV] ARM_JOINT_ALLOW_INFER=${ARM_JOINT_ALLOW_INFER}"
echo "[ENV] DISABLE_OTHER_ARTICULATIONS=${DISABLE_OTHER_ARTICULATIONS}"
echo "[ENV] COORD_INPUT_FRAME=${COORD_INPUT_FRAME}"
echo "[ENV] COORD_INPUT_IS_BOTTOM=${COORD_INPUT_IS_BOTTOM}"
echo "[ENV] M0609_TARGET_OBJECT_WIDTH_M=${M0609_TARGET_OBJECT_WIDTH_M}"
echo "[ENV] COORD_ONLY_CLOSED_JOINT=${COORD_ONLY_CLOSED_JOINT}"
echo "[ENV] GRIPPER_CLOSE_AT_MAX_WIDTH=${GRIPPER_CLOSE_AT_MAX_WIDTH}"
echo "[ENV] GRIPPER_CLOSE_MIN=${GRIPPER_CLOSE_MIN}"
echo "[ENV] GRIPPER_CONTACT_MARGIN_M=${GRIPPER_CONTACT_MARGIN_M:-}"
echo "[ENV] GRIPPER_CONTACT_MARGIN_MM=${GRIPPER_CONTACT_MARGIN_MM:-}"
echo "[ENV] SAFE_GRIP_PHYSICS_ENABLED=${SAFE_GRIP_PHYSICS_ENABLED}"
echo "[ENV] M0609_TEDDY_TARGET_WIDTH_M=${M0609_TEDDY_TARGET_WIDTH_M}"
echo "[ENV] M0609_TEDDY_PROXY_SHRINK_M=${M0609_TEDDY_PROXY_SHRINK_M}"
echo "[ENV] M0609_TEDDY_PROXY_HEIGHT_M=${M0609_TEDDY_PROXY_HEIGHT_M}"
echo "[ENV] M0609_TEDDY_MASS_KG=${M0609_TEDDY_MASS_KG}"
echo "[ENV] TARGET_STATIC=${TARGET_STATIC}"
echo "[ENV] TARGET_DYNAMIC=${TARGET_DYNAMIC}"
echo "[ENV] FINGER_STATIC=${FINGER_STATIC}"
echo "[ENV] FINGER_DYNAMIC=${FINGER_DYNAMIC}"
echo "[ENV] SYNC_MOTION_POLICY_BASE_TO_WORLD=${SYNC_MOTION_POLICY_BASE_TO_WORLD}"
echo "[ENV] SYNC_MOTION_POLICY_BASE_EVERY_STEP=${SYNC_MOTION_POLICY_BASE_EVERY_STEP}"
echo "[ENV] ISAACSIM_PATH=${ISAACSIM_PATH}"
echo "[ENV] ROS_DOMAIN_ID=${ROS_DOMAIN_ID}"
echo "[ENV] ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY}"
echo "[ENV] RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION}"
echo "[ENV] FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-}"
echo "[ISAAC] launching coordinate-only pick/load with WORLD coordinate passthrough + world-base motion sync"

"$ISAACSIM_PATH/python.sh" \
  m0609_pick_load_modular_ros.py \
  --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
