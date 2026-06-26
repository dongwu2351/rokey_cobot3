#!/usr/bin/env python3

import json
from pathlib import Path
from typing import Any

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


ORDER_FILE = Path("/tmp/mobile_manipulator_order.json")
ORDER_TOPIC = "/order_request"
CHECK_PERIOD_SEC = 0.2


class OrderRosBridge(Node):
    def __init__(self) -> None:
        super().__init__("order_ros_bridge")

        self.publisher = self.create_publisher(
            String,
            ORDER_TOPIC,
            10,
        )

        self.last_order_id: str | None = None
        self.last_modified_ns: int | None = None

        self.timer = self.create_timer(
            CHECK_PERIOD_SEC,
            self.check_order_file,
        )

        self.get_logger().info(
            f"주문 파일 감시 시작: {ORDER_FILE}"
        )
        self.get_logger().info(
            f"ROS 주문 토픽: {ORDER_TOPIC}"
        )

    def read_order(self) -> dict[str, Any] | None:
        if not ORDER_FILE.exists():
            return None

        try:
            with ORDER_FILE.open(
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

        except (OSError, json.JSONDecodeError) as error:
            self.get_logger().warning(
                f"주문 JSON 읽기 실패: {error}"
            )
            return None

        if not isinstance(data, dict):
            self.get_logger().warning(
                "주문 JSON의 최상위 형식이 객체가 아닙니다."
            )
            return None

        return data

    def check_order_file(self) -> None:
        if not ORDER_FILE.exists():
            return

        try:
            modified_ns = ORDER_FILE.stat().st_mtime_ns
        except OSError as error:
            self.get_logger().warning(
                f"주문 파일 상태 확인 실패: {error}"
            )
            return

        if self.last_modified_ns == modified_ns:
            return

        order = self.read_order()

        if order is None:
            return

        order_id = str(order.get("order_id", "")).strip()

        if not order_id:
            self.get_logger().warning(
                "주문 JSON에 order_id가 없습니다."
            )
            self.last_modified_ns = modified_ns
            return

        if order_id == self.last_order_id:
            self.last_modified_ns = modified_ns
            return

        message = String()
        message.data = json.dumps(
            order,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        self.publisher.publish(message)

        self.last_order_id = order_id
        self.last_modified_ns = modified_ns

        self.get_logger().info(
            f"ROS 주문 발행 완료: order_id={order_id}"
        )


def main(args=None) -> None:
    rclpy.init(args=args)

    node = OrderRosBridge()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
