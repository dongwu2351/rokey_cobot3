#!/usr/bin/env python3

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import yaml


BASE_DIR = Path(__file__).resolve().parent
PRODUCT_FILE = BASE_DIR / "config" / "products.yaml"

ORDER_FILE = Path("/tmp/mobile_manipulator_order.json")
STATUS_FILE = Path("/tmp/mobile_manipulator_order_status.json")


def load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"상품 설정 파일이 없습니다: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("products.yaml 형식이 올바르지 않습니다.")

    return data


def atomic_write_json(path: Path, data: dict) -> None:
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


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return None


def make_order_id() -> str:
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]

    return f"order_{now}_{suffix}"


def build_order(
    product_id: str,
    product: dict,
    quantity: int,
) -> dict:
    return {
        "order_id": make_order_id(),
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "state": "queued",
        "items": [
            {
                "product_id": product_id,
                "product_name": product["name"],
                "quantity": quantity,
            }
        ],
        "task": {
            "nav_goal": product["nav_goal"],
            "pick_position": product["pick_position"],
            "drop_position": product["drop_position"],
            "gripper_width_m": product[
                "gripper_width_m"
            ],
        },
    }


def show_product_card(
    product_id: str,
    product: dict,
) -> None:
    st.subheader(product["name"])

    image_relative_path = product.get("image")

    if image_relative_path:
        image_path = BASE_DIR / image_relative_path

        if image_path.exists():
            st.image(
                str(image_path),
                use_container_width=True,
            )
        else:
            st.info("상품 이미지 준비 중")

    st.write(product.get("description", ""))
    st.write(f"재고: {product.get('stock', 0)}개")

    quantity = st.number_input(
        "수량",
        min_value=1,
        max_value=int(product.get("stock", 1)),
        value=1,
        step=1,
        key=f"quantity_{product_id}",
    )

    if st.button(
        f"{product['name']} 주문하기",
        key=f"order_{product_id}",
        use_container_width=True,
    ):
        current_status = read_json(STATUS_FILE)

        if (
            current_status
            and current_status.get("state")
            in {
                "accepted",
                "navigating",
                "docking",
                "picking",
                "returning_home",
                "delivering",
            }
        ):
            st.error(
                "현재 다른 주문을 처리 중입니다."
            )
            return

        order = build_order(
            product_id=product_id,
            product=product,
            quantity=int(quantity),
        )

        atomic_write_json(
            ORDER_FILE,
            order,
        )

        st.session_state["last_order"] = order

        st.success(
            f"{product['name']} {quantity}개 주문이 "
            "접수되었습니다."
        )


def show_current_status() -> None:
    st.header("로봇 작업 상태")

    status = read_json(STATUS_FILE)

    if status is None:
        st.info("아직 실행 중인 작업이 없습니다.")
        return

    state_names = {
        "queued": "주문 대기",
        "accepted": "주문 접수",
        "navigating": "상품 위치로 이동 중",
        "docking": "정밀 도킹 중",
        "detecting": "상품 인식 중",
        "picking": "상품을 집는 중",
        "returning_home": "매니퓰레이터 복귀 중",
        "delivering": "배송 위치로 이동 중",
        "done": "주문 완료",
        "error": "오류 발생",
    }

    state = status.get("state", "unknown")
    display_state = state_names.get(
        state,
        state,
    )

    st.metric(
        label="현재 상태",
        value=display_state,
    )

    if status.get("order_id"):
        st.write(
            f"주문 번호: `{status['order_id']}`"
        )

    if status.get("message"):
        st.write(status["message"])

    progress_values = {
        "queued": 5,
        "accepted": 10,
        "navigating": 30,
        "docking": 45,
        "detecting": 55,
        "picking": 70,
        "returning_home": 85,
        "delivering": 90,
        "done": 100,
        "error": 0,
    }

    st.progress(
        progress_values.get(state, 0)
    )


def main() -> None:
    st.set_page_config(
        page_title="모바일 매니퓰레이터 주문 시스템",
        page_icon="🤖",
        layout="wide",
    )

    st.title(
        "모바일 매니퓰레이터 상품 주문 시스템"
    )

    st.caption(
        "상품을 선택하면 AMR이 상품 위치로 이동하고 "
        "M0609이 상품을 피킹합니다."
    )

    try:
        product_data = load_yaml(PRODUCT_FILE)
        products = product_data.get(
            "products",
            {},
        )

    except Exception as error:
        st.error(str(error))
        st.stop()

    if not products:
        st.warning("등록된 상품이 없습니다.")
        st.stop()

    st.header("상품 선택")

    product_entries = list(products.items())
    columns = st.columns(
        min(3, len(product_entries))
    )

    for index, (
        product_id,
        product,
    ) in enumerate(product_entries):
        column = columns[index % len(columns)]

        with column:
            with st.container(border=True):
                show_product_card(
                    product_id,
                    product,
                )

    st.divider()

    show_current_status()

    if st.button(
        "상태 새로고침",
        use_container_width=True,
    ):
        st.rerun()

    if "last_order" in st.session_state:
        with st.expander(
            "최근 주문 JSON 확인"
        ):
            st.json(
                st.session_state["last_order"]
            )


if __name__ == "__main__":
    main()
