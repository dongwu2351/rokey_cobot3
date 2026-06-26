#!/usr/bin/env python3
"""Run doll and teddy_bear coord checks from inside Isaac's active stage.

Paste into Isaac Script Editor:

exec(open("/home/yoonsik/cobot3_ws/isaacpjt/M0609/coord_check_active_stage_batch.py").read())
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import runpy
import sys


ROOT = Path("/home/yoonsik/cobot3_ws")
M0609_DIR = ROOT / "isaacpjt" / "M0609"
VISION_RESULT_DIR = ROOT / "isaacpjt" / "vision" / "vlm_test"
COORD_CHECK_PATH = M0609_DIR / "coord_check.py"

CHECKS = [
    {
        "label": "doll",
        "fallback_vision_result": VISION_RESULT_DIR / "main_vision_ver1_latest_doll_yforward_result.json",
        "prim_query": "doll",
        "output_json": "coord_check_doll_active_stage_result.json",
    },
    {
        "label": "teddy_bear",
        "fallback_vision_result": VISION_RESULT_DIR / "main_vision_ver1_latest_teddy_bear_image_center_yforward_result.json",
        "prim_query": "teddy_bear",
        "output_json": "coord_check_teddy_bear_active_stage_result.json",
    },
]


def _active_stage_available() -> bool:
    try:
        import omni.usd
    except Exception:
        return False
    stage = omni.usd.get_context().get_stage()
    return stage is not None


def _label_key(value: object) -> str:
    return "_".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def _selected_result_summary(result_path: Path) -> tuple[str, bool]:
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return "", False
    selected = payload.get("selected_result") or {}
    detection = selected.get("selected_detection") or {}
    label = str(detection.get("label") or "").strip()
    predicted = selected.get("predicted_object_world_xyz_m")
    usable = bool(label) and isinstance(predicted, list) and len(predicted) == 3
    return label, usable


def _result_is_usable_for_label(result_path: Path, label: str) -> bool:
    selected_label, usable = _selected_result_summary(result_path)
    return usable and _label_key(selected_label) == _label_key(label)


def _result_mentions_label(result_path: Path, label: str) -> bool:
    target = _label_key(label)
    selected_label, usable = _selected_result_summary(result_path)
    if usable and _label_key(selected_label) == target:
        return True
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    classes = payload.get("classes") or []
    return any(_label_key(item) == target for item in classes)


def _latest_result_for_label(label: str, fallback: Path) -> Path:
    candidates = sorted(
        VISION_RESULT_DIR.glob("main_vision_ver1*_result.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if _result_mentions_label(candidate, label):
            return candidate
    return fallback


def _result_path_for_check(check: dict[str, object]) -> Path:
    env_name = f"COORD_CHECK_{_label_key(check['label']).upper()}_RESULT_JSON"
    explicit = os.environ.get(env_name, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return _latest_result_for_label(
        label=str(check["label"]),
        fallback=Path(check["fallback_vision_result"]),
    )


def _print_planned_checks() -> None:
    for check in CHECKS:
        result_path = _result_path_for_check(check)
        usable = result_path.is_file() and _result_is_usable_for_label(
            result_path, str(check["label"])
        )
        status = "usable" if usable else "not-usable"
        print("[BATCH] planned", check["label"], f"({status}) ->", result_path)


def _run_one(check: dict[str, object]) -> int:
    result_path = _result_path_for_check(check)
    if not result_path.is_file():
        print("[BATCH] missing vision result:", result_path)
        return 3
    if not _result_is_usable_for_label(result_path, str(check["label"])):
        print("[BATCH] vision result has no selected world result:", result_path)
        return 4

    os.environ["COORD_CHECK_RESULT_JSON"] = str(result_path)
    os.environ["COORD_CHECK_PRIM_QUERY"] = str(check["prim_query"])
    os.environ["COORD_CHECK_OUTPUT_JSON"] = str(check["output_json"])
    os.environ.pop("COORD_CHECK_PRIM_PATH", None)
    os.environ.pop("COORD_CHECK_USD_FILE", None)

    print("=" * 80)
    print("[BATCH] label       :", check["label"])
    print("[BATCH] result json :", result_path)
    print("[BATCH] prim query  :", check["prim_query"])
    print("[BATCH] output json :", check["output_json"])

    sys.argv = [str(COORD_CHECK_PATH)]
    try:
        runpy.run_path(str(COORD_CHECK_PATH), run_name="__main__")
        return 0
    except SystemExit as exc:
        code = 0 if exc.code is None else int(exc.code)
        print("[BATCH] coord_check exit code:", code)
        return code


def main() -> None:
    if not _active_stage_available():
        print("[BATCH] No Isaac/Omniverse active stage is available.")
        _print_planned_checks()
        print("[BATCH] Run this file inside Isaac Script Editor:")
        print('exec(open("/home/yoonsik/cobot3_ws/isaacpjt/M0609/coord_check_active_stage_batch.py").read())')
        return

    codes = [_run_one(check) for check in CHECKS]
    print("=" * 80)
    print("[BATCH] result codes:", codes)
    print("[BATCH] summarize with:")
    for check in CHECKS:
        print(
            "python3 /home/yoonsik/cobot3_ws/isaacpjt/M0609/coord_check.py "
            f"--summarize-report {check['output_json']}"
        )


if __name__ == "__main__":
    main()
