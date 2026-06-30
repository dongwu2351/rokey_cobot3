#!/usr/bin/env python3

import json
import math
import os
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
import yaml


BASE_DIR = Path(__file__).resolve().parent
PRODUCT_FILE = BASE_DIR / "config" / "products.yaml"
ROUTE_DIR = BASE_DIR / "config" / "routes"
STATION_FILE = ROUTE_DIR / "stations.json"

ORDER_FILE = Path("/tmp/mobile_manipulator_order.json")
STATUS_FILE = Path("/tmp/mobile_manipulator_order_status.json")
M0609_COMMAND_FILE = Path("/tmp/m0609_pick_load_command.json")
DEFAULT_STATION_ID = "station_1"
DEFAULT_HOME_STATION_ID = "home"
DEFAULT_OBJECT_CATEGORY = "피킹 대상"
HOME_FINE_DISTANCE_M = 0.0
RETURN_HOME_COMMAND = "return_home"
MANUAL_CONTROL_SCRIPT = BASE_DIR / "manual_control_publish.py"


def load_products() -> dict[str, dict[str, Any]]:
    if not PRODUCT_FILE.exists():
        raise FileNotFoundError(
            f"상품 설정 파일이 없습니다: {PRODUCT_FILE}"
        )

    with PRODUCT_FILE.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("products.yaml 형식이 올바르지 않습니다.")

    products = data.get("products")

    if not isinstance(products, dict):
        raise ValueError("products.yaml에 products 항목이 없습니다.")

    object_products = load_object_products()
    if object_products:
        return {
            **object_products,
            **products,
        }

    return products


def load_json_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"설정 파일이 없습니다: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"설정 파일 형식이 올바르지 않습니다: {path}")

    return data


def load_station_config() -> dict[str, Any]:
    return load_json_config(STATION_FILE)


def load_product_route(product_id: str) -> dict[str, Any]:
    route = load_json_config(ROUTE_DIR / f"{product_id}.json")

    route_product_id = str(route.get("product_id", "")).strip()
    if route_product_id and route_product_id != product_id:
        raise ValueError(
            f"{product_id} route 파일의 product_id가 일치하지 않습니다."
        )

    return route


def load_stations() -> dict[str, dict[str, Any]]:
    data = load_station_config()
    stations = data.get("stations")

    if not isinstance(stations, dict):
        raise ValueError("stations.json에 stations 항목이 없습니다.")

    return stations


def load_objects() -> dict[str, dict[str, Any]]:
    data = load_station_config()
    objects = data.get("objects", {})

    if objects is None:
        return {}

    if not isinstance(objects, dict):
        raise ValueError("stations.json의 objects 항목 형식이 올바르지 않습니다.")

    return objects


def normalize_goal(goal: dict[str, Any], label: str) -> dict[str, Any]:
    try:
        yaw_deg = float(goal.get("yaw_deg", goal.get("yaw", 0.0)))
        normalized: dict[str, Any] = {
            "x": float(goal["x"]),
            "y": float(goal["y"]),
            "yaw_deg": yaw_deg,
            "align_yaw_deg": yaw_deg,
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label} goal 형식이 올바르지 않습니다.") from error

    optional_float_keys = (
        "align_yaw_deg",
        "fine_distance_m",
        "fine_distance",
        "nav_ready_timeout_sec",
    )
    optional_string_keys = (
        "goal_frame",
        "align_frame",
        "base_frame",
    )

    for key in optional_float_keys:
        if key in goal:
            normalized[key] = float(goal[key])

    for key in optional_string_keys:
        if key in goal:
            normali11ed[key] = str(goal[key])

    return normalized


def normalize_position(position: dict[str, Any], label: str) -> dict[str, Any]:
    try:
        return {
            "x": float(position["x"]),
            "y": float(position["y"]),
            "z": float(position.get("z", 0.0)),
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label} 위치 형식이 올바르지 않습니다.") from error


def normalize_xy_or_xyz_position(position: dict[str, Any], label: str) -> dict[str, Any]:
    try:
        normalized = {
            "x": float(position["x"]),
            "y": float(position["y"]),
        }
        if position.get("z") is not None:
            normalized["z"] = float(position["z"])
        return normalized
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{label} 위치 형식이 올바르지 않습니다.") from error


def require_finite_float(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} 값이 숫자가 아닙니다.") from error

    if not math.isfinite(number):
        raise ValueError(f"{label} 값이 유한한 숫자가 아닙니다.")

    return number


def natural_object_index(object_id: str) -> int:
    suffix = object_id.rsplit("_", 1)[-1]
    try:
        return int(suffix)
    except ValueError:
        return 999_999


def object_default_label(object_id: str) -> str:
    index = natural_object_index(object_id)
    if index != 999_999:
        return f"물체 {index}"
    return object_id


def object_info(object_id: str) -> dict[str, Any]:
    objects = load_objects()
    info = objects.get(object_id)

    if not isinstance(info, dict):
        raise ValueError(f"물체 설정이 없습니다: {object_id}")

    return info


def object_display_name(object_id: str, info: dict[str, Any] | None = None) -> str:
    data = info if info is not None else object_info(object_id)
    return str(
        data.get("display_name")
        or data.get("vision_text")
        or data.get("label")
        or data.get("name")
        or object_default_label(object_id)
    )


def object_vision_text(object_id: str, info: dict[str, Any] | None = None) -> str:
    data = info if info is not None else object_info(object_id)
    return str(
        data.get("vision_text")
        or data.get("label")
        or object_display_name(object_id, data)
    )


def object_approach_station_id(
    object_id: str,
    info: dict[str, Any] | None = None,
) -> str:
    data = info if info is not None else object_info(object_id)
    return str(data.get("approach_station_id") or DEFAULT_STATION_ID)


def object_pick_position(
    object_id: str,
    info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = info if info is not None else object_info(object_id)
    position = data.get("pick_position") or data.get("position")
    if not isinstance(position, dict):
        raise ValueError(f"{object_id}에 pick_position 또는 position이 없습니다.")
    return normalize_position(position, f"{object_id} pick_position")


def object_pre_place_position(
    object_id: str,
    info: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    data = info if info is not None else object_info(object_id)
    position = data.get("pre_place_position")
    if position is None:
        return None
    if not isinstance(position, dict):
        raise ValueError(f"{object_id} pre_place_position 형식이 올바르지 않습니다.")
    return normalize_xy_or_xyz_position(position, f"{object_id} pre_place_position")


def object_drop_position(
    object_id: str,
    info: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    data = info if info is not None else object_info(object_id)
    position = (
        data.get("drop_position")
        or data.get("tray_drop_position")
        or data.get("placing_position")
    )
    if position is None:
        return None
    if not isinstance(position, dict):
        raise ValueError(f"{object_id} drop_position 형식이 올바르지 않습니다.")
    return normalize_position(position, f"{object_id} drop_position")


def load_object_products() -> dict[str, dict[str, Any]]:
    objects = load_objects()
    products: dict[str, dict[str, Any]] = {}

    for object_id in sorted(objects, key=natural_object_index):
        info = objects[object_id]
        if not isinstance(info, dict):
            continue

        display_name = object_display_name(object_id, info)
        vision_text = object_vision_text(object_id, info)
        product = {
            "name": display_name,
            "short_name": display_name,
            "description": str(info.get("description", "비전 인식 후 피킹할 물체")),
            "category": str(info.get("category", DEFAULT_OBJECT_CATEGORY)),
            "price": int(info.get("price", 0)),
            "original_price": int(info.get("original_price", info.get("price", 0))),
            "stock": int(info.get("stock", 1)),
            "badge": str(info.get("badge", "비전인식")),
            "image": info.get("image"),
            "object_id": object_id,
            "vision_text": vision_text,
            "approach_station_id": object_approach_station_id(object_id, info),
            "pick_position": object_pick_position(object_id, info),
            "gripper_width_m": float(info.get("gripper_width_m", 0.05)),
        }
        pre_place_position = object_pre_place_position(object_id, info)
        if pre_place_position is not None:
            product["pre_place_position"] = pre_place_position
        drop_position = object_drop_position(object_id, info)
        if drop_position is not None:
            product["drop_position"] = drop_position
        products[object_id] = product

    return products


def pickup_goal_from_route(product_id: str) -> dict[str, Any]:
    route = load_product_route(product_id)
    waypoints = route.get("waypoints")

    if not isinstance(waypoints, list) or not waypoints:
        raise ValueError(f"{product_id} route에 waypoints가 없습니다.")

    pickup_waypoints = [
        waypoint
        for waypoint in waypoints
        if isinstance(waypoint, dict)
        and str(waypoint.get("type", "pickup")) == "pickup"
    ]
    selected_waypoint = (
        pickup_waypoints[-1]
        if pickup_waypoints
        else waypoints[-1]
    )

    if not isinstance(selected_waypoint, dict):
        raise ValueError(f"{product_id} route waypoint 형식이 올바르지 않습니다.")

    goal = selected_waypoint.get("goal")
    if not isinstance(goal, dict):
        raise ValueError(f"{product_id} route waypoint에 goal이 없습니다.")

    return normalize_goal(goal, f"{product_id} pickup")


def station_info(station_id: str) -> dict[str, Any]:
    stations = load_stations()
    station = stations.get(station_id)

    if not isinstance(station, dict):
        raise ValueError(f"스테이션 설정이 없습니다: {station_id}")

    return station


def station_goal(station_id: str) -> dict[str, Any]:
    station = station_info(station_id)

    goal = station.get("goal", station)
    if not isinstance(goal, dict):
        raise ValueError(f"{station_id} goal 형식이 올바르지 않습니다.")

    return normalize_goal(goal, station_id)


def return_home_goal(station_id: str = DEFAULT_HOME_STATION_ID) -> dict[str, Any]:
    goal = station_goal(station_id)
    goal.setdefault("fine_distance_m", HOME_FINE_DISTANCE_M)
    return goal


def station_display_name(station_id: str) -> str:
    station = station_info(station_id)
    return str(station.get("name", station_id))


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    temp_path = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )
        file.flush()
        os.fsync(file.fileno())

    os.replace(temp_path, path)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            return data

    except (OSError, json.JSONDecodeError):
        return None

    return None


def make_order_id(prefix: str = "order") -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{prefix}_{timestamp}_{suffix}"


def is_robot_busy() -> bool:
    status = read_json(STATUS_FILE)

    if status is None:
        return False

    busy_states = {
        "queued",
        "accepted",
        "navigating",
        "docking",
        "detecting",
        "picking",
        "running",
        "returning_home",
        "delivering",
    }

    state = status.get("state")
    if state not in busy_states:
        return False

    return not can_replace_status_with_new_order(status)


def can_replace_status_with_new_order(status: dict[str, Any] | None) -> bool:
    if not isinstance(status, dict):
        return False

    replaceable_states = {
        "queued",
        "accepted",
        "returning_home",
    }
    return (
        status.get("command") == RETURN_HOME_COMMAND
        and status.get("state") in replaceable_states
    )


def get_cart() -> list[dict[str, Any]]:
    cart = st.session_state.setdefault("cart", [])

    if not isinstance(cart, list):
        st.session_state["cart"] = []
        return st.session_state["cart"]

    for item in cart:
        if not isinstance(item, dict):
            continue

        unit_price = int(item.get("unit_price", 0))
        item["quantity"] = 1
        item["total_price"] = unit_price

    return cart


def add_to_cart(
    product_id: str,
    product: dict[str, Any],
    quantity: int,
) -> None:
    cart = get_cart()
    stock = int(product.get("stock", 0))
    quantity = 1

    for item in cart:
        if item.get("product_id") != product_id:
            continue

        st.warning(f"{product['name']}은 이미 장바구니에 담겨 있습니다.")
        return

    if stock <= 0:
        st.error("선택한 상품의 재고가 없습니다.")
        return

    unit_price = int(product.get("price", 0))
    cart.append(
        {
            "product_id": product_id,
            "product_name": product["name"],
            "quantity": quantity,
            "unit_price": unit_price,
            "total_price": unit_price * quantity,
        }
    )
    st.success(f"{product['name']} {quantity}개를 장바구니에 담았습니다.")


def remove_from_cart(product_id: str) -> None:
    st.session_state["cart"] = [
        item
        for item in get_cart()
        if item.get("product_id") != product_id
    ]
    st.rerun()


def clear_cart() -> None:
    st.session_state["cart"] = []
    st.rerun()


def cart_product_summary(cart: list[dict[str, Any]]) -> str:
    if not cart:
        return "주문 상품"

    first_name = str(cart[0].get("product_name", "주문 상품"))
    if len(cart) == 1:
        return first_name

    return f"{first_name} 외 {len(cart) - 1}개"


def create_order(
    cart: list[dict[str, Any]],
    products: dict[str, dict[str, Any]],
    return_station_id: str = DEFAULT_HOME_STATION_ID,
    cancel_previous: bool = False,
    supersedes_order_id: str | None = None,
) -> dict[str, Any]:
    if not cart:
        raise ValueError("장바구니가 비어 있습니다.")

    items: list[dict[str, Any]] = []
    route_steps: list[dict[str, Any]] = []
    object_sequence: list[dict[str, Any]] = []
    vision_targets: list[dict[str, Any]] = []
    first_nav_goal: dict[str, Any] | None = None

    for cart_item in cart:
        product_id = str(cart_item["product_id"])
        product = products.get(product_id)

        if product is None:
            raise ValueError(f"상품 설정을 찾을 수 없습니다: {product_id}")

        quantity = int(cart_item.get("quantity", 0))
        stock = int(product.get("stock", 0))

        if quantity <= 0:
            raise ValueError(f"{product['name']} 수량이 올바르지 않습니다.")
        if quantity != 1:
            raise ValueError(f"{product['name']}은 상품당 1개만 주문할 수 있습니다.")
        if quantity > stock:
            raise ValueError(f"{product['name']} 수량이 재고보다 많습니다.")

        unit_price = int(product.get("price", 0))
        object_id = str(product.get("object_id", product_id)).strip()
        vision_text = str(product.get("vision_text") or product["name"])
        approach_station_id = str(
            product.get("approach_station_id") or DEFAULT_STATION_ID
        )
        approach_station_name = station_display_name(approach_station_id)
        pick_position = product.get("pick_position")

        if not isinstance(pick_position, dict):
            pick_position = product["pick_position"]

        pick_position = normalize_position(
            pick_position,
            f"{object_id} pick_position",
        )
        pre_place_position = product.get("pre_place_position")
        if pre_place_position is not None:
            if not isinstance(pre_place_position, dict):
                raise ValueError(f"{object_id} pre_place_position 형식이 올바르지 않습니다.")
            pre_place_position = normalize_xy_or_xyz_position(
                pre_place_position,
                f"{object_id} pre_place_position",
            )

        item = {
            "product_id": product_id,
            "product_name": product["name"],
            "object_id": object_id,
            "vision_text": vision_text,
            "quantity": quantity,
            "unit_price": unit_price,
            "total_price": unit_price * quantity,
            "pick_position": pick_position,
        }
        if pre_place_position is not None:
            item["pre_place_position"] = pre_place_position
        items.append(item)

        if product.get("object_id"):
            pickup_goal = station_goal(approach_station_id)
        else:
            pickup_goal = pickup_goal_from_route(product_id)

        if first_nav_goal is None:
            first_nav_goal = dict(pickup_goal)

        pick_target = {
            "object_id": object_id,
            "object_name": product["name"],
            "vision_text": vision_text,
            "frame": str(product.get("pick_frame", "world")),
            "position": pick_position,
            "gripper_width_m": float(product.get("gripper_width_m", 0.05)),
        }
        if pre_place_position is not None:
            pick_target["pre_place_position"] = pre_place_position
        sequence_index = len(object_sequence) + 1
        object_sequence.append(
            {
                "index": sequence_index,
                "product_id": product_id,
                "object_id": object_id,
                "object_name": product["name"],
                "vision_text": vision_text,
                "approach_station_id": approach_station_id,
                "pick_target": pick_target,
            }
        )
        vision_targets.append(
            {
                "index": sequence_index,
                "object_id": object_id,
                "text": vision_text,
                "classes": [vision_text],
                "pick_target": pick_target,
            }
        )

        route_steps.append(
            {
                "type": "move",
                "step_id": f"move_{object_id}_approach",
                "role": "object_approach",
                "product_id": product_id,
                "product_name": product["name"],
                "object_id": object_id,
                "vision_text": vision_text,
                "station_id": approach_station_id,
                "station_name": approach_station_name,
                "quantity": quantity,
                "goal": pickup_goal,
            }
        )
        route_steps.append(
            {
                "type": "pick",
                "step_id": f"pick_{product_id}",
                "role": "vision_pick",
                "product_id": product_id,
                "product_name": product["name"],
                "object_id": object_id,
                "vision_text": vision_text,
                "vision_classes": [vision_text],
                "quantity": quantity,
                "pick_position": pick_position,
                "pick_target": pick_target,
                "pre_place_position": pre_place_position,
                "drop_position": product.get("drop_position"),
                "gripper_width_m": float(product.get("gripper_width_m", 0.05)),
            }
        )

    route_steps.append(
        {
            "type": "move",
            "step_id": f"move_{return_station_id}",
            "role": "return_home",
            "station_id": return_station_id,
            "station_name": station_display_name(return_station_id),
            "goal": return_home_goal(return_station_id),
        }
    )

    total_quantity = sum(int(item["quantity"]) for item in items)
    total_price = sum(int(item["total_price"]) for item in items)

    task = {
        "nav_goal": first_nav_goal,
        "object_sequence": object_sequence,
        "vision_targets": vision_targets,
        "route_plan": {
            "start_station_id": DEFAULT_HOME_STATION_ID,
            "return_station_id": return_station_id,
            "vision_targets": vision_targets,
            "steps": route_steps,
        },
    }

    order = {
        "order_id": make_order_id(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "state": "queued",
        "customer": {
            "delivery_station": return_station_id,
        },
        "items": items,
        "total_quantity": total_quantity,
        "total_price": total_price,
        "task": task,
    }

    if cancel_previous:
        order["cancel_previous"] = True
        task["cancel_previous"] = True
        if supersedes_order_id:
            order["supersedes_order_id"] = supersedes_order_id

    return order


def create_return_home_order(
    station_id: str = DEFAULT_HOME_STATION_ID,
) -> dict[str, Any]:
    home_goal = return_home_goal(station_id)
    home_name = station_display_name(station_id)
    route_steps = [
        {
            "type": "move",
            "step_id": f"move_{station_id}",
            "role": "return_home",
            "station_id": station_id,
            "station_name": home_name,
            "goal": home_goal,
        }
    ]

    return {
        "order_id": make_order_id("return_home"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "state": "queued",
        "command": "return_home",
        "cancel_previous": True,
        "customer": {
            "delivery_station": station_id,
        },
        "items": [],
        "total_quantity": 0,
        "total_price": 0,
        "task": {
            "cancel_previous": True,
            "nav_goal": home_goal,
            "route_plan": {
                "start_station_id": station_id,
                "return_station_id": station_id,
                "steps": route_steps,
            },
        },
    }


def create_direct_move_order(
    x: float,
    y: float,
    yaw_deg: float,
) -> dict[str, Any]:
    yaw = require_finite_float(yaw_deg, "yaw")
    goal = {
        "x": require_finite_float(x, "x"),
        "y": require_finite_float(y, "y"),
        "yaw_deg": yaw,
        "align_yaw_deg": yaw,
    }
    route_steps = [
        {
            "type": "move",
            "step_id": "move_manual_goal",
            "role": "manual_move",
            "product_name": "직접 입력 위치",
            "goal": goal,
        }
    ]

    return {
        "order_id": make_order_id("manual_move"),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "state": "queued",
        "command": "manual_move",
        "cancel_previous": True,
        "customer": {
            "delivery_station": "manual_goal",
        },
        "items": [],
        "total_quantity": 0,
        "total_price": 0,
        "task": {
            "cancel_previous": True,
            "nav_goal": goal,
            "route_plan": {
                "start_station_id": DEFAULT_HOME_STATION_ID,
                "return_station_id": "manual_goal",
                "steps": route_steps,
            },
        },
    }


def submit_order(products: dict[str, dict[str, Any]]) -> None:
    status = read_json(STATUS_FILE)
    replace_previous_order = can_replace_status_with_new_order(status)

    if is_robot_busy():
        st.error(
            "현재 로봇이 다른 주문을 처리하고 있습니다. "
            "작업 완료 후 다시 주문해 주세요."
        )
        return

    cart = get_cart()

    if not cart:
        st.error("장바구니에 담긴 상품이 없습니다.")
        return

    try:
        order = create_order(
            cart=cart,
            products=products,
            cancel_previous=replace_previous_order,
            supersedes_order_id=(
                str(status.get("order_id"))
                if replace_previous_order and isinstance(status, dict)
                else None
            ),
        )
    except Exception as error:
        st.error(str(error))
        return

    atomic_write_json(ORDER_FILE, order)

    product_summary = cart_product_summary(order["items"])
    initial_status = {
        "order_id": order["order_id"],
        "state": "queued",
        "product_name": product_summary,
        "quantity": order["total_quantity"],
        "message": (
            f"{product_summary} 총 {order['total_quantity']}개 주문이 접수되었습니다."
        ),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if replace_previous_order:
        initial_status["message"] = (
            "복귀 명령을 중단하고 새 주문을 접수했습니다."
        )
        initial_status["supersedes_order_id"] = order.get("supersedes_order_id")

    atomic_write_json(STATUS_FILE, initial_status)

    st.session_state["cart"] = []
    st.session_state["last_order"] = order
    st.session_state["order_success_message"] = (
        f"{product_summary} 주문이 접수되었습니다."
    )

    st.rerun()


def submit_direct_move(x: float, y: float, yaw_deg: float) -> None:
    try:
        order = create_direct_move_order(x, y, yaw_deg)
    except Exception as error:
        st.error(str(error))
        return

    atomic_write_json(ORDER_FILE, order)

    initial_status = {
        "order_id": order["order_id"],
        "state": "queued",
        "command": "manual_move",
        "product_name": "직접 입력 위치",
        "quantity": 0,
        "message": (
            f"직접 입력 위치로 이동 명령을 발행했습니다. "
            f"x={float(x):.3f}, y={float(y):.3f}, yaw={float(yaw_deg):.1f}"
        ),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_json(STATUS_FILE, initial_status)

    st.session_state["last_order"] = order
    st.session_state["order_success_message"] = "직접 이동 명령을 발행했습니다."
    st.rerun()


def submit_return_home() -> None:
    try:
        order = create_return_home_order()
    except Exception as error:
        st.error(str(error))
        return

    atomic_write_json(ORDER_FILE, order)

    initial_status = {
        "order_id": order["order_id"],
        "state": "queued",
        "command": "return_home",
        "product_name": "초기 위치 복귀",
        "quantity": 0,
        "message": "기존 이동 명령을 정리하고 초기 위치로 복귀합니다.",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_json(STATUS_FILE, initial_status)

    st.session_state["cart"] = []
    st.session_state["last_order"] = order
    st.session_state["order_success_message"] = (
        "초기 위치 복귀 명령을 발행했습니다."
    )

    st.rerun()


def submit_joint_command(joint_values_deg: list[float], steps: int) -> None:
    try:
        values = [
            require_finite_float(value, f"joint {index}")
            for index, value in enumerate(joint_values_deg, start=1)
        ]
        command_steps = max(1, int(steps))
    except Exception as error:
        st.error(str(error))
        return

    command = [
        sys.executable,
        str(MANUAL_CONTROL_SCRIPT),
        "joint",
        "--joints-deg",
        *[str(value) for value in values],
        "--steps",
        str(command_steps),
        "--command-file",
        str(M0609_COMMAND_FILE),
    ]

    try:
        completed = subprocess.run(
            command,
            cwd=str(BASE_DIR),
            check=False,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except Exception as error:
        st.error(f"관절 명령 스크립트 실행 실패: {error}")
        return

    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        st.error(f"관절 명령 발행 실패: {detail}")
        return

    st.session_state["manual_success_message"] = (
        "M0609 joint 1~6 관절 명령을 발행했습니다."
    )
    st.session_state["last_joint_command_output"] = completed.stdout.strip()
    st.rerun()


def submit_gripper_command(width_mm: float) -> None:
    try:
        width = require_finite_float(width_mm, "gripper width")
        if width < 0.0:
            raise ValueError("gripper width는 0 mm 이상이어야 합니다.")
    except Exception as error:
        st.error(str(error))
        return

    command = [
        sys.executable,
        str(MANUAL_CONTROL_SCRIPT),
        "gripper",
        "--width-mm",
        str(width),
        "--command-file",
        str(M0609_COMMAND_FILE),
    ]

    try:
        completed = subprocess.run(
            command,
            cwd=str(BASE_DIR),
            check=False,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except Exception as error:
        st.error(f"그리퍼 명령 스크립트 실행 실패: {error}")
        return

    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        st.error(f"그리퍼 명령 발행 실패: {detail}")
        return

    st.session_state["manual_success_message"] = (
        f"M0609 gripper width {width:.1f} mm 명령을 발행했습니다."
    )
    st.session_state["last_gripper_command_output"] = completed.stdout.strip()
    st.rerun()


def apply_custom_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f7f8fa;
        }

        .block-container {
            max-width: 1320px;
            padding-top: 1rem;
            padding-bottom: 4rem;
        }

        [data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0.96);
        }

        .shop-logo {
            color: #1976d2;
            font-size: 34px;
            line-height: 1;
            font-weight: 900;
            letter-spacing: -1.5px;
            white-space: nowrap;
        }

        .shop-logo-sub {
            color: #64748b;
            font-size: 12px;
            margin-top: 4px;
            font-weight: 600;
        }

        .top-information {
            color: #64748b;
            font-size: 14px;
            text-align: right;
        }

        .category-menu {
            display: flex;
            gap: 28px;
            padding: 13px 20px;
            margin-bottom: 18px;
            border-top: 1px solid #e5e7eb;
            border-bottom: 1px solid #e5e7eb;
            background: #ffffff;
            border-radius: 10px;
            font-size: 15px;
            font-weight: 700;
        }

        .hero-banner {
            padding: 42px 46px;
            border-radius: 20px;
            margin: 12px 0 30px 0;
            background: linear-gradient(
                125deg,
                #e5f2ff 0%,
                #f5faff 55%,
                #eef8ff 100%
            );
            border: 1px solid #d8eaff;
        }

        .hero-small {
            color: #1976d2;
            font-size: 15px;
            font-weight: 800;
            margin-bottom: 10px;
        }

        .hero-title {
            color: #162033;
            font-size: 34px;
            line-height: 1.25;
            font-weight: 900;
            letter-spacing: -1.3px;
            margin-bottom: 12px;
        }

        .hero-description {
            color: #64748b;
            font-size: 17px;
            line-height: 1.7;
        }

        .section-title {
            color: #172033;
            font-size: 25px;
            font-weight: 900;
            letter-spacing: -0.7px;
            margin: 12px 0 5px 0;
        }

        .section-description {
            color: #64748b;
            margin-bottom: 18px;
        }

        .product-image-placeholder {
            height: 230px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #f1f5f9;
            color: #94a3b8;
            border-radius: 12px;
            font-size: 15px;
            margin-bottom: 10px;
        }

        .product-category {
            color: #64748b;
            font-size: 13px;
            font-weight: 700;
            margin-top: 8px;
        }

        .product-name {
            color: #172033;
            font-size: 18px;
            font-weight: 800;
            line-height: 1.4;
            margin-top: 5px;
        }

        .product-description {
            color: #6b7280;
            font-size: 14px;
            line-height: 1.5;
            min-height: 43px;
            margin-top: 4px;
        }

        .original-price {
            color: #9ca3af;
            font-size: 14px;
            text-decoration: line-through;
            margin-top: 10px;
        }

        .product-price {
            color: #111827;
            font-size: 24px;
            font-weight: 900;
            margin-top: -3px;
        }

        .delivery-badge {
            display: inline-block;
            color: #1976d2;
            background: #e7f2ff;
            border-radius: 6px;
            padding: 4px 8px;
            margin-top: 7px;
            font-size: 12px;
            font-weight: 800;
        }

        .stock-text {
            color: #64748b;
            font-size: 13px;
            margin-top: 8px;
        }

        .cart-title {
            color: #172033;
            font-size: 25px;
            font-weight: 900;
            margin: 18px 0 10px 0;
        }

        .cart-row-name {
            color: #172033;
            font-size: 16px;
            font-weight: 800;
            margin: 0;
        }

        .cart-row-text {
            color: #172033;
            font-size: 15px;
            font-weight: 700;
            margin: 0;
        }

        .cart-total {
            color: #111827;
            font-size: 17px;
            font-weight: 900;
            margin: 12px 0;
        }

        .status-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 16px;
            padding: 24px;
            margin-top: 14px;
        }

        .status-name {
            color: #64748b;
            font-size: 14px;
            font-weight: 700;
        }

        .status-value {
            color: #172033;
            font-size: 22px;
            font-weight: 900;
            margin-top: 5px;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border: 1px solid #e8ebef;
            border-radius: 16px;
            box-shadow: 0 3px 14px rgba(15, 23, 42, 0.055);
            overflow: hidden;
        }

        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: #cbd5e1;
            box-shadow: 0 7px 22px rgba(15, 23, 42, 0.09);
        }

        .stButton > button {
            min-height: 43px;
            border-radius: 8px;
            font-size: 15px;
            font-weight: 800;
        }

        div[data-testid="stTextInput"] input {
            border-radius: 9px;
            min-height: 46px;
        }

        div[data-testid="stNumberInput"] input {
            text-align: center;
        }

        .footer-text {
            color: #94a3b8;
            text-align: center;
            font-size: 13px;
            margin-top: 48px;
            padding-top: 24px;
            border-top: 1px solid #e5e7eb;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_product_image(product: dict[str, Any]) -> None:
    relative_path = product.get("image")

    if relative_path:
        image_path = BASE_DIR / relative_path

        if image_path.exists():
            st.image(
                str(image_path),
                use_container_width=True,
            )
            return

    st.markdown(
        """
        <div class="product-image-placeholder">
            상품 이미지 준비 중
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_product_card(
    product_id: str,
    product: dict[str, Any],
) -> None:
    show_product_image(product)

    category = product.get("category", "기타")
    name = product.get("name", product_id)
    description = product.get("description", "")
    price = int(product.get("price", 0))
    original_price = int(product.get("original_price", price))
    stock = int(product.get("stock", 0))
    badge = product.get("badge", "로봇배송")

    st.markdown(
        f"""
        <div class="product-category">{category}</div>
        <div class="product-name">{name}</div>
        <div class="product-description">{description}</div>
        <div class="original-price">{original_price:,}원</div>
        <div class="product-price">{price:,}원</div>
        <span class="delivery-badge">{badge}</span>
        <div class="stock-text">남은 재고 {stock}개</div>
        """,
        unsafe_allow_html=True,
    )

    if stock <= 0:
        st.button(
            "품절",
            key=f"sold_out_{product_id}",
            disabled=True,
            use_container_width=True,
        )
        return

    quantity = st.number_input(
        "수량",
        min_value=1,
        max_value=1,
        value=1,
        step=1,
        disabled=True,
        key=f"quantity_{product_id}",
    )

    if st.button(
        "담기",
        key=f"add_{product_id}",
        type="primary",
        use_container_width=True,
    ):
        add_to_cart(
            product_id=product_id,
            product=product,
            quantity=int(quantity),
        )

    cart_quantity = sum(
        int(item.get("quantity", 0))
        for item in get_cart()
        if item.get("product_id") == product_id
    )

    if cart_quantity > 0:
        st.caption(f"장바구니에 {cart_quantity}개 담김")


def show_cart_summary(products: dict[str, dict[str, Any]]) -> None:
    cart = get_cart()

    st.markdown(
        """
        <div class="cart-title">장바구니</div>
        """,
        unsafe_allow_html=True,
    )

    if not cart:
        st.info("상품을 담으면 주문하기 버튼이 나타납니다.")
        if st.button(
            "초기위치로 복귀",
            key="return_home_empty_cart",
            use_container_width=True,
        ):
            submit_return_home()
        return

    total_quantity = sum(int(item.get("quantity", 0)) for item in cart)
    total_price = sum(int(item.get("total_price", 0)) for item in cart)

    for item in cart:
        product_id = str(item.get("product_id", ""))
        product_name = str(item.get("product_name", product_id))
        quantity = int(item.get("quantity", 0))
        total_item_price = int(item.get("total_price", 0))

        name_column, quantity_column, price_column, action_column = st.columns(
            [3.4, 1.0, 1.4, 1.0],
            vertical_alignment="center",
        )

        with name_column:
            st.markdown(
                f'<p class="cart-row-name">{product_name}</p>',
                unsafe_allow_html=True,
            )

        with quantity_column:
            st.markdown(
                f'<p class="cart-row-text">{quantity}개</p>',
                unsafe_allow_html=True,
            )

        with price_column:
            st.markdown(
                f'<p class="cart-row-text">{total_item_price:,}원</p>',
                unsafe_allow_html=True,
            )

        with action_column:
            if st.button(
                "삭제",
                key=f"remove_{product_id}",
                use_container_width=True,
            ):
                remove_from_cart(product_id)

    st.markdown(
        f'<div class="cart-total">총 {total_quantity}개 · {total_price:,}원</div>',
        unsafe_allow_html=True,
    )

    clear_column, home_column, order_column = st.columns([1, 1, 2])

    with clear_column:
        if st.button(
            "비우기",
            key="clear_cart",
            use_container_width=True,
        ):
            clear_cart()

    with home_column:
        if st.button(
            "초기위치로 복귀",
            key="return_home_from_cart",
            use_container_width=True,
        ):
            submit_return_home()

    with order_column:
        if st.button(
            "주문하기",
            key="submit_cart_order",
            type="primary",
            use_container_width=True,
        ):
            submit_order(products)


def show_order_status() -> None:
    status = read_json(STATUS_FILE)

    state_names = {
        "queued": "주문 접수",
        "accepted": "주문 확인",
        "navigating": "상품 위치로 이동 중",
        "docking": "상품 앞에 접근 중",
        "detecting": "주문 상품 확인 중",
        "picking": "상품을 담는 중",
        "running": "상품을 담는 중",
        "returning_home": "초기 위치로 복귀 중",
        "delivering": "수령 장소로 배송 중",
        "done": "배송 완료",
        "error": "배송 준비 오류",
    }

    progress_values = {
        "queued": 5,
        "accepted": 10,
        "navigating": 30,
        "docking": 45,
        "detecting": 55,
        "picking": 70,
        "running": 70,
        "returning_home": 82,
        "delivering": 92,
        "done": 100,
        "error": 0,
    }

    if status is None:
        st.info("아직 접수된 주문이 없습니다.")
        return

    state = status.get("state", "unknown")
    display_state = state_names.get(state, state)
    product_name = status.get("product_name", "주문 상품")

    st.markdown(
        f"""
        <div class="status-card">
            <div class="status-name">현재 주문 상태</div>
            <div class="status-value">{display_state}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(progress_values.get(state, 0))
    st.write(f"상품: **{product_name}**")

    if status.get("order_id"):
        st.caption(f"주문번호: {status['order_id']}")

    if status.get("message"):
        st.write(status["message"])

    if state == "done":
        if status.get("command") == "return_home":
            st.success("초기 위치 복귀가 완료되었습니다.")
        else:
            st.success("주문하신 상품의 배송이 완료되었습니다.")

    elif state == "error":
        st.error(
            status.get(
                "message",
                "주문 처리 중 문제가 발생했습니다.",
            )
        )


def show_manual_control_panel() -> None:
    st.markdown(
        """
        <div class="section-title">
            수동 제어
        </div>
        <div class="section-description">
            직접 입력한 관절 각도와 AMR 목표 위치를 테스트합니다.
        </div>
        """,
        unsafe_allow_html=True,
    )

    manual_success = st.session_state.pop("manual_success_message", None)
    if manual_success:
        st.success(manual_success)

    joint_columns = st.columns(6)
    joint_values: list[float] = []

    for index, column in enumerate(joint_columns, start=1):
        with column:
            joint_values.append(
                float(
                    st.number_input(
                        f"Joint {index}",
                        value=0.0,
                        step=1.0,
                        format="%.3f",
                        key=f"manual_joint_{index}",
                    )
                )
            )

    joint_steps_column, joint_button_column = st.columns([1, 2])

    with joint_steps_column:
        joint_steps = int(
            st.number_input(
                "Joint steps",
                min_value=1,
                max_value=1000,
                value=60,
                step=5,
                key="manual_joint_steps",
            )
        )

    with joint_button_column:
        if st.button(
            "관절 각도 Publish",
            key="manual_publish_joints",
            type="primary",
            use_container_width=True,
        ):
            submit_joint_command(joint_values, joint_steps)

    if "last_joint_command_output" in st.session_state:
        with st.expander("최근 관절 명령 확인"):
            try:
                st.json(json.loads(st.session_state["last_joint_command_output"]))
            except (TypeError, json.JSONDecodeError):
                st.code(str(st.session_state["last_joint_command_output"]))

    st.divider()

    gripper_width_column, gripper_button_column = st.columns([1, 2])

    with gripper_width_column:
        gripper_width_mm = float(
            st.number_input(
                "Gripper width mm",
                min_value=0.0,
                max_value=100.0,
                value=50.0,
                step=1.0,
                format="%.1f",
                key="manual_gripper_width_mm",
            )
        )

    with gripper_button_column:
        if st.button(
            "그리퍼 너비 Publish",
            key="manual_publish_gripper",
            type="primary",
            use_container_width=True,
        ):
            submit_gripper_command(gripper_width_mm)

    if "last_gripper_command_output" in st.session_state:
        with st.expander("최근 그리퍼 명령 확인"):
            try:
                st.json(json.loads(st.session_state["last_gripper_command_output"]))
            except (TypeError, json.JSONDecodeError):
                st.code(str(st.session_state["last_gripper_command_output"]))

    st.divider()

    pose_x_column, pose_y_column, pose_yaw_column = st.columns(3)

    with pose_x_column:
        goal_x = float(
            st.number_input(
                "AMR X",
                value=0.0,
                step=0.1,
                format="%.3f",
                key="manual_goal_x",
            )
        )

    with pose_y_column:
        goal_y = float(
            st.number_input(
                "AMR Y",
                value=0.0,
                step=0.1,
                format="%.3f",
                key="manual_goal_y",
            )
        )

    with pose_yaw_column:
        goal_yaw = float(
            st.number_input(
                "AMR yaw deg",
                value=90.0,
                step=5.0,
                format="%.3f",
                key="manual_goal_yaw",
            )
        )

    home_column, move_column = st.columns([1, 2])

    with home_column:
        if st.button(
            "초기위치로 복귀",
            key="manual_return_home",
            use_container_width=True,
        ):
            submit_return_home()

    with move_column:
        if st.button(
            "입력 위치로 이동",
            key="manual_move_to_pose",
            type="primary",
            use_container_width=True,
        ):
            submit_direct_move(goal_x, goal_y, goal_yaw)


def main() -> None:
    st.set_page_config(
        page_title="RoboMart",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    apply_custom_style()

    try:
        products = load_products()

    except Exception as error:
        st.error(str(error))
        st.stop()

    logo_column, search_column, info_column = st.columns(
        [1.2, 4.5, 1.5],
        vertical_alignment="center",
    )

    with logo_column:
        st.markdown(
            """
            <div class="shop-logo">RoboMart</div>
            <div class="shop-logo-sub">MOBILE ROBOT DELIVERY</div>
            """,
            unsafe_allow_html=True,
        )

    with search_column:
        search_text = st.text_input(
            "상품 검색",
            placeholder="찾고 싶은 상품을 검색하세요",
            label_visibility="collapsed",
        )

    with info_column:
        st.markdown(
            """
            <div class="top-information">
                주문조회 · 로봇배송
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="category-menu">
            <span>전체상품</span>
            <span>음료</span>
            <span>간식</span>
            <span>피킹 대상</span>
            <span>생활용품</span>
            <span>로봇배송 안내</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-small">ROBO DELIVERY SERVICE</div>
            <div class="hero-title">
                주문한 상품을<br>
                모바일 매니퓰레이터가 직접 배송합니다
            </div>
            <div class="hero-description">
                상품 위치까지 자율주행하고,
                주문 상품을 확인한 뒤
                안전하게 피킹하여 전달합니다.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    product_tab, status_tab = st.tabs(
        [
            "상품 둘러보기",
            "주문 조회",
        ]
    )

    with product_tab:
        category_names = sorted(
            {
                str(product.get("category", "기타"))
                for product in products.values()
            }
        )

        selected_category = st.radio(
            "카테고리 선택",
            options=["전체", *category_names],
            horizontal=True,
        )

        st.markdown(
            """
            <div class="section-title">
                오늘의 로봇배송 상품
            </div>
            <div class="section-description">
                원하는 상품을 선택하면
                모바일 매니퓰레이터가 배송을 시작합니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

        normalized_search = search_text.strip().lower()
        filtered_products: list[tuple[str, dict[str, Any]]] = []

        for product_id, product in products.items():
            category = str(product.get("category", "기타"))

            searchable_text = " ".join(
                [
                    str(product.get("name", "")),
                    str(product.get("short_name", "")),
                    str(product.get("description", "")),
                    category,
                ]
            ).lower()

            category_matches = (
                selected_category == "전체"
                or category == selected_category
            )

            search_matches = (
                not normalized_search
                or normalized_search in searchable_text
            )

            if category_matches and search_matches:
                filtered_products.append(
                    (
                        product_id,
                        product,
                    )
                )

        if not filtered_products:
            st.warning("검색 조건에 맞는 상품이 없습니다.")

        else:
            columns_per_row = 3

            for row_start in range(
                0,
                len(filtered_products),
                columns_per_row,
            ):
                row_products = filtered_products[
                    row_start:
                    row_start + columns_per_row
                ]

                columns = st.columns(columns_per_row)

                for index, (
                    product_id,
                    product,
                ) in enumerate(row_products):
                    with columns[index]:
                        with st.container(border=True):
                            show_product_card(
                                product_id=product_id,
                                product=product,
                            )

        show_cart_summary(products)

    with status_tab:
        st.markdown(
            """
            <div class="section-title">
                주문 배송 조회
            </div>
            <div class="section-description">
                현재 모바일 매니퓰레이터의
                배송 진행 상태를 확인할 수 있습니다.
            </div>
            """,
            unsafe_allow_html=True,
        )

        show_order_status()

        refresh_column, home_column = st.columns([1, 1])

        with refresh_column:
            if st.button(
                "배송 상태 새로고침",
                use_container_width=True,
            ):
                st.rerun()

        with home_column:
            if st.button(
                "초기위치로 복귀",
                key="return_home",
                use_container_width=True,
            ):
                submit_return_home()

    success_message = st.session_state.pop(
        "order_success_message",
        None,
    )

    if success_message:
        st.success(success_message)

    if "last_order" in st.session_state:
        with st.expander("최근 주문 정보 확인"):
            st.json(st.session_state["last_order"])

    show_manual_control_panel()

    st.markdown(
        """
        <div class="footer-text">
            RoboMart · Autonomous Mobile Manipulator Delivery System
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
