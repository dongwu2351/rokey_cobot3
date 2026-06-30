# rokey_cobot3


# 아래 링크에서 꼭 colcon build 하기
https://rainy-cream-352.notion.site/Isaac-Sim_-3_ST-381450ef7c5980da84b4f6d70861a6cd?p=381450ef7c5980b087cfd8536c1abc7c&pm=s





## 터미널별 실행 순서

아래 순서대로 각 터미널을 열어 실행합니다. ROS/Isaac 관련 터미널은 같은 ROS domain과 FastDDS profile을 사용합니다.

### 기존 실행 환경 정리

새로 실행하기 전에 이전 프로세스와 `/tmp` bridge 파일을 정리합니다.

```bash
cd ~/cobot3_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export PYTHONPATH=$PWD/isaacpjt:${PYTHONPATH}
export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

```bash
pkill -f nav_align_approach.py
pkill -f main_vision_test.py
pkill -f m0609_pick_load_ros_file_bridge_safe.py
pkill -f m0609_pick_load_ros_file_bridge.py
```

```bash
rm -f /tmp/m0609_pick_load_command.json
rm -f /tmp/m0609_pick_load_status.json
rm -f /tmp/m0609_pick_load_status.json*.tmp
rm -f /tmp/m0609_pick_load_command.json*.tmp
```

### 터미널 1: M0609 실행

```bash
cd ~/cobot3_ws/isaacpjt/M0609
export ISAACSIM_PATH=~/dev_ws/isaac_sim/isaacsim
DISABLE_OTHER_ARTICULATIONS=0 bash run_m0609_pick_load_ros.sh
```

이 터미널이 `/m0609/pick_load_command`를 받아 `/tmp/m0609_pick_load_command.json`으로 넘기고, Isaac Sim에서 M0609 pick/load를 실제 수행합니다.

### 터미널 2: RViz open

```bash
cd ~/cobot3_ws/isaacpjt

source /opt/ros/humble/setup.bash
source ~/IsaacSim-ros_workspaces/humble_ws/install/setup.bash
source ~/cobot3_ws/install/setup.bash

export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE=~/IsaacSim-ros_workspaces/humble_ws/fastdds.xml
export CARTER_MAP=~/IsaacSim-ros_workspaces/humble_ws/src/navigation/carter_navigation/maps/integration_cart_two.yaml

ros2 launch carter_navigation carter_navigation_2d.launch.py map:=$CARTER_MAP
```

### 터미널 3: UI runner 실행

```bash
source /opt/ros/humble/setup.bash
source ~/IsaacSim-ros_workspaces/humble_ws/install/setup.bash
source ~/cobot3_ws/install/setup.bash

export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE=~/IsaacSim-ros_workspaces/humble_ws/fastdds.xml

cd ~/cobot3_ws
python3 isaacpjt/main_ui_test.py --ignore-existing-order
```

`main_ui_test.py`는 Streamlit UI가 만든 `/tmp/mobile_manipulator_order.json`을 읽어 AMR route plan, vision 요청, M0609 pick/load 명령을 처리합니다.

### 터미널 4: Streamlit UI 실행

```bash
source /opt/ros/humble/setup.bash
source ~/IsaacSim-ros_workspaces/humble_ws/install/setup.bash
source ~/cobot3_ws/install/setup.bash

export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE=~/IsaacSim-ros_workspaces/humble_ws/fastdds.xml

cd ~/cobot3_ws
python3 -m streamlit run isaacpjt/mobile_order_ui/order_ui.py --server.address 127.0.0.1 --server.port 8501
```


브라우저에서 `http://127.0.0.1:8501`로 접속합니다.











#### 모듈/스크립트 직접 실행 방법 ####

아래 명령들은 `~/cobot3_ws` 기준에서 ROS 환경과 `PYTHONPATH`를 먼저 맞춘 뒤 실행합니다. `navigation`, `vision`, `M0609`은 `isaacpjt` 폴더가 Python import root에 있어야 합니다.

공통 준비:

```bash
cd ~/cobot3_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export PYTHONPATH=$PWD/isaacpjt:${PYTHONPATH}
export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE=~/IsaacSim-ros_workspaces/humble_ws/fastdds.xml
```

navigation 모듈 실행:

```bash
python3 -m navigation \
  --goal 3.779 4.773 90 \
  --align-yaw 90 \
  --fine-distance 0.80
```

vision TF/카메라 프레임 확인:

```bash
python3 -m vision.frames --world-frame world --camera-frame Camera --print-matrix
```

vision 캡처 스크립트 실행:

```bash
python3 isaacpjt/main_vision_test.py \
  --goal 3.779 4.773 90 \
  --align-yaw 90 \
  --fine-distance 0.80 \
  --camera-joints-deg 0 0 90 0 90 0 \
  --output-dir captures
```

M0609 pick/load 명령 스크립트 실행:

```bash
cd ~/cobot3_ws/isaacpjt/M0609
python3 send_pick_load_command.py \
  --start 0.30 0.40 0.15 \
  --end -0.50 0.00 0.60 \
  --frame world \
  --gripper-width-m 0.05
```

M0609 status 모니터링:

```bash
cd ~/cobot3_ws/isaacpjt/M0609
python3 monitor_pick_load_ros.py
```

UI runner 스크립트 실행:

```bash
cd ~/cobot3_ws
python3 isaacpjt/main_ui_test.py --ignore-existing-order
```

Streamlit UI 스크립트 실행:

```bash
cd ~/cobot3_ws
python3 -m streamlit run isaacpjt/mobile_order_ui/order_ui.py --server.address 127.0.0.1 --server.port 8501
```

Python script에서 모듈 import 확인:

```bash
python3 -c "from navigation import AmrNavigator; from vision import VisionSnapshotClient; from M0609.robot_arm import PickLoadClient; print('modular imports OK')"
```

이 워크스페이스는 Isaac Sim 기반 M0609 로봇팔, AMR navigation, RGB/depth vision, UI 코드를 모듈화해서 사용하는 ROS2 프로젝트입니다.

주요 폴더:

| 폴더 | 역할 |
| --- | --- |
| `isaacpjt/M0609` | M0609 로봇팔 움직임, Isaac Sim pick/load, ROS 파일 브리지 |
| `isaacpjt/navigation` | AMR 이동, Nav2 goal 전송, yaw 정렬, 미세 접근 |
| `isaacpjt/vision` | RGB/depth/camera_info 수신, pointcloud 생성, TF 조회, YOLOE/VLM helper |
| `isaacpjt/ui` | UI 관련 코드 |
| `src/cobot3` | ROS2 `ament_python` 패키지, 설치형 ROS 노드 |

## 공통 실행 환경

ROS Python 모듈(`rclpy`, `sensor_msgs`, `nav2_msgs`, `cv_bridge`)은 기본 쉘에서 바로 import되지 않을 수 있습니다. 실행 전 ROS와 워크스페이스 setup을 source 해야 합니다.

```bash
cd ~/cobot3_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
```

`isaacpjt` 아래 모듈들은 `from navigation`, `from vision`, `from M0609`처럼 `isaacpjt` 폴더를 import root로 보고 작성되어 있습니다. 따라서 실행 위치를 `~/cobot3_ws/isaacpjt`로 두거나 `PYTHONPATH`를 지정해야 합니다.

```bash
cd ~/cobot3_ws
export PYTHONPATH=$PWD/isaacpjt:${PYTHONPATH}
```

Isaac Sim/Nav2와 같은 ROS graph를 보도록 아래 환경 변수를 맞춥니다.

```bash
export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

FastDDS profile 파일이 있으면 함께 지정합니다.

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=~/IsaacSim-ros_workspaces/humble_ws/fastdds.xml
```

일부 vision 실행 파일(`vision/frames.py`, `main_vision_test.py`, `main_vlm_test.py`, `main_vlm_picking_test.py`)은 위 ROS 환경 기본값을 코드에서 자동 보정합니다.

## navigation

AMR 단독 실행 진입점은 `isaacpjt/navigation/__main__.py`입니다. 내부적으로 `AmrNavigator`가 Nav2 goal 전송, 도착 후 yaw 정렬, 전진 미세 접근, 최종 yaw 정렬을 수행합니다.

기본 실행:

```bash
cd ~/cobot3_ws/isaacpjt
python3 -m navigation
```

목표 좌표를 지정해서 실행:

```bash
cd ~/cobot3_ws/isaacpjt
python3 -m navigation \
  --goal 3.779 4.773 90 \
  --align-yaw 90 \
  --fine-distance 0.80
```

옵션 확인:

```bash
python3 -m navigation --help
```

주요 옵션:

| 옵션 | 설명 |
| --- | --- |
| `--goal X Y YAW_DEG` | Nav2 목표 위치와 방향 |
| `--align-yaw DEG` | 도착 후 정렬할 yaw |
| `--fine-distance M` | 정렬 후 전진 미세 접근 거리 |
| `--goal-frame` | goal frame, 기본 `map` |
| `--align-frame` | yaw 정렬 기준 frame, 기본 `map` |
| `--base-frame` | AMR base frame, 기본 `base_link` |
| `--no-odom-yaw-fallback` | TF가 없을 때 odom/amcl yaw fallback 비활성화 |
| `--nav-ready-timeout SEC` | Nav2 readiness 대기 시간 |

### navigation ROS 통신

`isaacpjt/navigation/amr_navigator.py` 기준입니다.

| 방향 | 이름 | 타입/용도 |
| --- | --- | --- |
| Action client | `/navigate_to_pose` | `nav2_msgs/action/NavigateToPose`, Nav2 목표 이동 |
| Publish | `/cmd_vel` | `geometry_msgs/Twist`, yaw 정렬과 미세 접근 속도 명령 |
| Subscribe | `/chassis/odom` | `nav_msgs/Odometry`, odom 위치/yaw fallback |
| Subscribe | `/amcl_pose` | `geometry_msgs/PoseWithCovarianceStamped`, map 기준 위치/yaw fallback |
| TF lookup | `map -> base_link` | 현재 yaw 확인 |
| Service client | `/bt_navigator/get_state` | Nav2 lifecycle active 확인 |
| Service client | `/planner_server/get_state` | Nav2 lifecycle active 확인 |
| Service client | `/controller_server/get_state` | Nav2 lifecycle active 확인 |
| Topic check | `/clock`, `/map` | simulation time/map publisher 확인 |
| Optional relay | `/front_2d_lidar/scan -> /scan` | `/scan`이 없고 front lidar만 있을 때 AMCL용 relay |

## M0609

M0609 로봇팔 제어는 ROS가 Isaac Sim 내부 객체를 직접 제어하는 구조가 아닙니다. ROS 노드는 `std_msgs/String` JSON 명령을 publish하고, 파일 브리지가 그 명령을 `/tmp` JSON 파일에 씁니다. Isaac Sim 쪽 `m0609_pick_load_modular_ros.py`가 파일을 polling해서 실제 pick/load, joint, gripper 명령을 수행합니다.







### 터미널 1: Isaac Sim + ROS 파일 브리지 실행

권장 실행:

```bash
cd ~/cobot3_ws/isaacpjt/M0609
export ISAACSIM_PATH=~/dev_ws/isaac_sim/isaacsim
DISABLE_OTHER_ARTICULATIONS=0 bash run_m0609_pick_load_ros.sh
```

`run_m0609_pick_load_ros.sh`는 ROS 파일 브리지를 먼저 띄운 뒤 Isaac Python으로 `m0609_pick_load_modular_ros.py`를 실행합니다. 필요하면 `ISAACSIM_PATH`, `SCENE_USD`, command/status 파일 경로를 환경 변수로 바꿔 실행합니다.

`run_m0609_pick_load_ros.sh`가 하는 일:

- ROS 환경 설정: `ROS_DISTRO`, `ROS_DOMAIN_ID`, `ROS_LOCALHOST_ONLY`, `RMW_IMPLEMENTATION`
- Isaac Sim 경로 탐색: `ISAACSIM_PATH`
- USD scene 경로 탐색: `SCENE_USD`
- robot prim path 설정: `ROBOT_CONTAINER_PRIM_PATH`, `ARTICULATION_ROOT_PRIM_PATH`, `MANIPULATOR_PRIM_PATH`
- gripper/link 설정: `EE_LINK_NAME`, `GRIPPER_JOINTS`
- command/status 파일 설정: `PICK_LOAD_COMMAND_FILE`, `PICK_LOAD_STATUS_FILE`
- ROS topic 설정: `ROS_COMMAND_TOPIC`, `ROS_STATUS_TOPIC`
- `m0609_pick_load_ros_file_bridge.py` 실행
- Isaac Python으로 `m0609_pick_load_modular_ros.py` 실행

주요 환경 변수:

```bash
export ISAACSIM_PATH=~/dev_ws/isaac_sim/isaacsim
export SCENE_USD=~/cobot3_ws/isaacpjt/M0609/integration_first.usd
export PICK_LOAD_COMMAND_FILE=/tmp/m0609_pick_load_command.json
export PICK_LOAD_STATUS_FILE=/tmp/m0609_pick_load_status.json
export ROS_COMMAND_TOPIC=/m0609/pick_load_command
export ROS_STATUS_TOPIC=/m0609/pick_load_status
export COORD_INPUT_FRAME=world
export COORD_INPUT_IS_BOTTOM=0
export COORD_ONLY_CLOSED_JOINT=0.42
```

### 터미널 2: pick/load 명령 전송

```bash
cd ~/cobot3_ws/isaacpjt/M0609
python3 send_pick_load_command.py \
  --start 0.30 0.40 0.15 \
  --end -0.50 0.00 0.60 \
  --frame world \
  --gripper-width-m 0.05
```

전송되는 JSON 예시:

```json
{
  "id": "1782440000000",
  "mode": "coord_only",
  "frame": "world",
  "start": [0.3, 0.4, 0.15],
  "end": [-0.5, 0.0, 0.6],
  "gripper_width_m": 0.05
}
```

### 관절 제어

현재 M0609 arm joint 1~6 조회:

```bash
cd ~/cobot3_ws/isaacpjt/M0609
python3 send_pick_load_command.py --get-joints
```

6개 관절을 degree로 지정:

```bash
python3 send_pick_load_command.py --arm-joints-deg 0 0 90 0 90 0
```

6개 관절을 radian으로 지정:

```bash
python3 send_pick_load_command.py --arm-joints-rad 0 0 1.5708 0 1.5708 0
```

단일 관절 제어:

```bash
python3 send_pick_load_command.py --joint-index 3 --joint-deg 45
```

### gripper 단독 제어

```bash
python3 send_pick_load_command.py --gripper-only --gripper-close-joint 0.42
python3 send_pick_load_command.py --gripper-only --gripper-width-m 0.05
```

### M0609 ROS 통신

| 방향 | 이름 | 타입/용도 |
| --- | --- | --- |
| Publish | `/m0609/pick_load_command` | `std_msgs/String`, JSON command |
| Subscribe | `/m0609/pick_load_status` | `std_msgs/String`, JSON status |
| File write | `/tmp/m0609_pick_load_command.json` | ROS bridge가 Isaac 쪽으로 넘기는 command file |
| File read/publish | `/tmp/m0609_pick_load_status.json` | Isaac이 쓰고 ROS bridge가 publish하는 status file |

명령 mode:

| mode | 설명 |
| --- | --- |
| `coord_only` | `start`, `end` 좌표 기반 pick/load |
| `joint_control` | M0609 arm joint 1~6 제어 |
| `get_joints` | 현재 M0609 arm joint 조회 |
| `gripper_only` | gripper link/joint 값만 적용 |

상태 state:

| state | 설명 |
| --- | --- |
| `waiting_command` | Isaac 쪽이 command 대기 중 |
| `running` | pick/load 실행 중 |
| `done` | pick/load 완료 |
| `joint_status` | joint 조회 결과 |
| `joint_done` | joint 제어 완료 |
| `gripper_done` | gripper 제어 완료 |
| `command_error`, `joint_error`, `gripper_error`, `failed`, `error` | 오류 |

상태 모니터링:

```bash
cd ~/cobot3_ws/isaacpjt/M0609
python3 monitor_pick_load_ros.py
```

또는 ROS CLI:

```bash
ros2 topic echo /m0609/pick_load_status
```

## vision

vision은 크게 세 부분으로 나뉩니다.

| 파일 | 역할 |
| --- | --- |
| `vision/capture.py` | RGB/depth/camera_info 한 쌍을 캡처하고 pointcloud 생성 |
| `vision/frames.py` | camera/end-effector/AMR TF pose 조회와 좌표 변환 |
| `vision/vlm.py` | YOLOE segmentation helper |

### TF/프레임 확인

```bash
cd ~/cobot3_ws/isaacpjt
python3 -m vision.frames --world-frame world --camera-frame Camera --print-matrix
```

옵션 확인:

```bash
python3 -m vision.frames --help
```

주요 옵션:

| 옵션 | 설명 |
| --- | --- |
| `--world-frame` | 기본 `world` |
| `--camera-frame` | camera frame 직접 지정 |
| `--rgb-frame`, `--depth-frame` | RGB/depth frame 직접 지정 |
| `--end-effector-frame` | 기본 `link_6` |
| `--amr-frame` | 기본 odom child frame 또는 `base_link` |
| `--camera-info-topic` | 기본 `/camera_info` |
| `--rgb-topic` | 기본 `/rgb` |
| `--depth-topic` | 기본 `/depth` |
| `--amr-odom-topic` | 기본 `/chassis/odom` |
| `--point-camera X Y Z` | camera 좌표를 world로 변환 |
| `--point-world X Y Z` | world 좌표를 camera로 변환 |

### RGB/depth 캡처와 pointcloud 생성

`VisionSnapshotClient`는 아래 topic을 사용합니다.

| 방향 | 이름 | 타입/용도 |
| --- | --- | --- |
| Subscribe | `/rgb` | `sensor_msgs/Image`, RGB image |
| Subscribe | `/depth` | `sensor_msgs/Image`, depth image |
| Subscribe | `/camera_info` | `sensor_msgs/CameraInfo`, intrinsics |
| Publish | `/vision_test/pointcloud` | `sensor_msgs/PointCloud2`, depth 기반 pointcloud |

AMR 이동 후 M0609를 카메라 자세로 보내고 캡처:

```bash
cd ~/cobot3_ws/isaacpjt
python3 main_vision_test.py --output-dir captures
```

옵션 확인:

```bash
python3 main_vision_test.py --help
```

주요 옵션:

| 옵션 | 설명 |
| --- | --- |
| `--goal X Y YAW_DEG` | AMR 목표 |
| `--camera-joints-deg J1 J2 J3 J4 J5 J6` | 캡처 전 M0609 camera pose |
| `--rgb-topic`, `--depth-topic`, `--camera-info-topic` | 카메라 입력 topic |
| `--pointcloud-topic` | 기본 `/vision_test/pointcloud` |
| `--output-dir` | RGB/depth/PLY 저장 위치 |
| `--vision-timeout` | vision topic 대기 시간 |
| `--pointcloud-stride` | pointcloud sampling stride |
| `--min-depth`, `--max-depth` | depth filtering 범위 |

생성 파일:

- `rgb_YYYYMMDD_HHMMSS.png`
- `depth_YYYYMMDD_HHMMSS.npy`
- `depth_YYYYMMDD_HHMMSS.png`
- `pointcloud_YYYYMMDD_HHMMSS.ply`

### YOLOE/VLM segmentation 테스트

이미지 또는 ROS `/rgb` 프레임에서 객체를 segmentation하고 world 좌표를 계산합니다.

```bash
cd ~/cobot3_ws/isaacpjt
python3 main_vlm_test.py --classes teddy_bear
```

로컬 이미지로 테스트:

```bash
python3 main_vlm_test.py \
  --image ./vision/vlm_test/test.png \
  --classes teddy_bear \
  --mock-mask-center 640 400
```

주요 입력:

- `/rgb`
- `/camera_info`
- TF camera pose
- 선택적으로 `/chassis/odom`

출력:

- segmentation overlay image
- mask image
- result JSON
- mask center pixel
- world xyz 예측값
- asset/reference 좌표가 있으면 XY error

### YOLOE/VLM pick 계획과 M0609 명령 연동

`main_vlm_picking_test.py`는 segmentation 결과로 pick start를 계산하고, 옵션에 따라 M0609 pick/load command까지 전송합니다.

계획만 실행:

```bash
cd ~/cobot3_ws/isaacpjt
python3 main_vlm_picking_test.py --classes doll
```

계획 후 M0609 pick 명령까지 전송:

```bash
python3 main_vlm_picking_test.py \
  --classes doll \
  --send-pick \
  --drop-world 3.632485 6.064734 0.340 \
  --allow-uncentered-pick
```

주요 옵션:

| 옵션 | 설명 |
| --- | --- |
| `--classes` | YOLOE prompt/class |
| `--target-world-z` | 물체가 놓인 world z plane |
| `--reference-world`, `--reference-world-xy` | 오차 계산용 기준 물체 좌표 |
| `--camera-info-fallback d455i-rgb` | `/camera_info` 없을 때 D455i RGB intrinsics fallback |
| `--camera-ray-convention isaac-usd\|ros-optical` | camera ray convention |
| `--send-pick` | M0609 command 전송 |
| `--drop-world X Y Z` | M0609 place/drop 위치 |
| `--pick-command-frame` | `world`, `odom`, `map`, `robot_local`, `base`, `base_link` |
| `--pick-offset`, `--pick-offset-mm` | 보정 offset |
| `--pick-offset-frame` | `world`, `camera`, `end_effector`, `robot_base` |
| `--gripper-close-joint` | gripper close joint 직접 지정 |

## 통합 실행

### AMR 이동 후 M0609 pick/load

`main_1st.py`는 `navigation.AmrNavigator`로 AMR 이동을 완료한 뒤, `M0609.robot_arm.PickLoadClient`로 pick/load 명령을 보냅니다.

```bash
cd ~/cobot3_ws/isaacpjt
python3 main_1st.py \
  --goal 3.779 4.773 90 \
  --align-yaw 90 \
  --fine-distance 0.80 \
  --pick 4.907639 6.904580 0.252067 \
  --drop 3.632485 6.064734 0.340 \
  --frame world
```

실행 전에 M0609 터미널에서 `run_m0609_pick_load_ros.sh`가 먼저 실행되어 있어야 `/m0609/pick_load_command` subscriber가 생깁니다.

### AMR 이동 후 M0609 camera pose 후 vision capture

```bash
cd ~/cobot3_ws/isaacpjt
python3 main_vision_test.py \
  --goal 3.779 4.773 90 \
  --align-yaw 90 \
  --fine-distance 0.80 \
  --camera-joints-deg 0 0 90 0 90 0 \
  --output-dir captures
```

## 색상 감지 ROS 노드

`src/cobot3`는 설치형 ROS2 `ament_python` 패키지입니다. `setup.py`의 console script 기준 실행명은 `m0609_color_detector`입니다.

빌드가 필요하면:

```bash
cd ~/cobot3_ws
colcon build --packages-select cobot3
source install/setup.bash
```

실행:

```bash
ros2 run cobot3 m0609_color_detector --ros-args \
  -p rgb_topic:=/rgb \
  -p color_id_topic:=/color_id \
  -p show_debug:=false
```

ROS 통신:

| 방향 | 이름 | 타입/용도 |
| --- | --- | --- |
| Subscribe | `/rgb` | `sensor_msgs/Image`, HSV 기반 파랑/초록 검출 |
| Publish | `/color_id` | `std_msgs/Int32`, `0=UNKNOWN`, `1=BLUE`, `2=GREEN` |

주요 parameter:

- `rgb_topic`: 기본 `/rgb`
- `color_id_topic`: 기본 `/color_id`
- `min_area`: 기본 `400`
- `stable_count`: 기본 `3`
- `show_debug`: 기본 `false`
- `roi_x_min`, `roi_x_max`, `roi_y_min`, `roi_y_max`

## 전체 ROS 통신 요약

| 기능 | Topic/Action/Service | 타입 | 설명 |
| --- | --- | --- | --- |
| AMR Nav2 | `/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | AMR 목표 이동 |
| AMR cmd | `/cmd_vel` | `geometry_msgs/Twist` | 정렬/미세 접근 속도 명령 |
| AMR odom | `/chassis/odom` | `nav_msgs/Odometry` | 위치/yaw fallback |
| AMR localization | `/amcl_pose` | `geometry_msgs/PoseWithCovarianceStamped` | map 기준 pose fallback |
| Lidar relay | `/front_2d_lidar/scan -> /scan` | `sensor_msgs/LaserScan` | AMCL scan fallback |
| Camera RGB | `/rgb` | `sensor_msgs/Image` | vision/color/VLM 입력 |
| Camera depth | `/depth` | `sensor_msgs/Image` | depth/pointcloud 입력 |
| Camera intrinsics | `/camera_info` | `sensor_msgs/CameraInfo` | pixel to 3D 변환 |
| Vision pointcloud | `/vision_test/pointcloud` | `sensor_msgs/PointCloud2` | depth 기반 pointcloud |
| M0609 command | `/m0609/pick_load_command` | `std_msgs/String` JSON | pick/load/joint/gripper command |
| M0609 status | `/m0609/pick_load_status` | `std_msgs/String` JSON | Isaac 실행 상태 |
| Color detector | `/color_id` | `std_msgs/Int32` | `0=UNKNOWN`, `1=BLUE`, `2=GREEN` |

## 문제 해결

### `ModuleNotFoundError: No module named 'rclpy'`

ROS setup이 source되지 않은 상태입니다.

```bash
source /opt/ros/humble/setup.bash
source ~/cobot3_ws/install/setup.bash
```

### `ModuleNotFoundError: No module named 'navigation'` 또는 `No module named 'M0609'`

`isaacpjt`가 Python import path에 없는 상태입니다.

```bash
cd ~/cobot3_ws
export PYTHONPATH=$PWD/isaacpjt:${PYTHONPATH}
```

또는 `cd ~/cobot3_ws/isaacpjt`에서 실행합니다.

### `/m0609/pick_load_command` subscriber가 없다는 warning

M0609 파일 브리지가 실행되지 않았거나, ROS domain이 다릅니다.

확인:

```bash
ros2 topic info /m0609/pick_load_command
echo $ROS_DOMAIN_ID
echo $ROS_LOCALHOST_ONLY
echo $RMW_IMPLEMENTATION
```

먼저 실행:

```bash
cd ~/cobot3_ws/isaacpjt/M0609
export ISAACSIM_PATH=~/dev_ws/isaac_sim/isaacsim
DISABLE_OTHER_ARTICULATIONS=0 bash run_m0609_pick_load_ros.sh
```

### Nav2 readiness timeout

`AmrNavigator`는 `/clock`, `/map`, Nav2 lifecycle node 상태, pose source를 확인한 뒤 goal을 보냅니다.

확인:

```bash
ros2 topic list
ros2 topic echo /clock
ros2 topic echo /map
ros2 service list | grep get_state
ros2 topic echo /amcl_pose
ros2 topic echo /chassis/odom
```

### `/scan`이 없고 AMCL이 localization하지 못하는 경우

`/front_2d_lidar/scan` publisher가 있으면 `AmrNavigator`가 `/scan`으로 relay합니다. 둘 다 없으면 lidar/Isaac bridge 쪽 topic을 먼저 확인해야 합니다.

```bash
ros2 topic info /front_2d_lidar/scan
ros2 topic info /scan
```

### ROS log 파일 쓰기 오류

일부 제한 환경에서는 `~/.ros/log`에 쓰지 못해 ROS node 시작이 실패할 수 있습니다. 이때는 log directory를 `/tmp`로 지정합니다.

```bash
mkdir -p /tmp/ros-log
export ROS_LOG_DIR=/tmp/ros-log
```

## 점검 명령

문법 확인:

```bash
cd ~/cobot3_ws
python3 -m py_compile \
  isaacpjt/navigation/__main__.py \
  isaacpjt/navigation/amr_navigator.py \
  isaacpjt/vision/capture.py \
  isaacpjt/vision/frames.py \
  isaacpjt/vision/vlm.py \
  isaacpjt/M0609/robot_arm/pick_load_client.py \
  isaacpjt/M0609/m0609_pick_load_ros_file_bridge.py \
  isaacpjt/M0609/send_pick_load_command.py \
  isaacpjt/main_1st.py \
  isaacpjt/main_vision_test.py \
  isaacpjt/main_vlm_test.py \
  isaacpjt/main_vlm_picking_test.py \
  src/cobot3/cobot3/m0609_color_detector.py
```

ROS Python import 확인:

```bash
cd ~/cobot3_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 -c "import rclpy; import sensor_msgs; import nav2_msgs; import cv_bridge; print('ROS Python imports OK')"
```

모듈 import 확인:

```bash
cd ~/cobot3_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
export PYTHONPATH=$PWD/isaacpjt:${PYTHONPATH}
python3 -c "from navigation import AmrNavigator; from vision import VisionSnapshotClient; from M0609.robot_arm import PickLoadClient; print('modular imports OK')"
```
