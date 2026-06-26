#!/usr/bin/env python3
"""Run coord_check.py from inside Isaac's active stage.

Paste this file into Isaac Script Editor with:

exec(open("/home/yoonsik/cobot3_ws/isaacpjt/M0609/coord_check_active_stage_runner.py").read())

Optional env overrides before running:
- COORD_CHECK_RESULT_JSON: main_vision_ver1 result JSON
- COORD_CHECK_PRIM_QUERY: prim name query, e.g. doll or teddy_bear
- COORD_CHECK_PRIM_PATH: exact prim path(s), comma-separated
- COORD_CHECK_OUTPUT_JSON: output report path/name
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import sys


ROOT = Path("/home/yoonsik/cobot3_ws")
M0609_DIR = ROOT / "isaacpjt" / "M0609"
VISION_RESULT_DIR = ROOT / "isaacpjt" / "vision" / "vlm_test"
COORD_CHECK_PATH = M0609_DIR / "coord_check.py"


def _active_stage_available() -> bool:
    try:
        import omni.usd
    except Exception:
        return False
    stage = omni.usd.get_context().get_stage()
    return stage is not None


def _latest_vision_result_json() -> Path:
    candidates = sorted(
        VISION_RESULT_DIR.glob("main_vision_ver1*_result.json"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise RuntimeError(f"No main_vision_ver1 result JSON found under {VISION_RESULT_DIR}")
    return candidates[-1]


def _selected_label(result_json: Path) -> str:
    payload = json.loads(result_json.read_text(encoding="utf-8"))
    selected = payload.get("selected_result") or {}
    detection = selected.get("selected_detection") or {}
    label = str(detection.get("label") or "").strip()
    return label


def _vision_result_is_usable(result_json: Path) -> bool:
    try:
        payload = json.loads(result_json.read_text(encoding="utf-8"))
    except Exception:
        return False
    selected = payload.get("selected_result") or {}
    detection = selected.get("selected_detection") or {}
    label = str(detection.get("label") or "").strip()
    predicted = selected.get("predicted_object_world_xyz_m")
    return bool(label) and isinstance(predicted, list) and len(predicted) == 3


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text).strip("._-") or "object"


def configure_env() -> tuple[Path, str, str]:
    result_json_text = os.environ.get("COORD_CHECK_RESULT_JSON", "").strip()
    result_json = Path(result_json_text).expanduser() if result_json_text else _latest_vision_result_json()
    if not result_json.is_absolute():
        result_json = (Path.cwd() / result_json).resolve()
    if not _vision_result_is_usable(result_json):
        raise RuntimeError(
            f"Vision result has no selected world result: {result_json}. "
            "Run main_vision_ver1 with a visible detection first."
        )

    label = _selected_label(result_json)
    prim_query = os.environ.get("COORD_CHECK_PRIM_QUERY", "").strip() or label
    output_json = os.environ.get("COORD_CHECK_OUTPUT_JSON", "").strip()
    if not output_json:
        output_json = f"coord_check_{_safe_name(prim_query)}_active_stage_result.json"

    os.environ["COORD_CHECK_RESULT_JSON"] = str(result_json)
    os.environ["COORD_CHECK_PRIM_QUERY"] = prim_query
    os.environ["COORD_CHECK_OUTPUT_JSON"] = output_json
    os.environ.pop("COORD_CHECK_USD_FILE", None)
    return result_json, prim_query, output_json


def main() -> None:
    if not _active_stage_available():
        print("[RUNNER] No Isaac/Omniverse active stage is available.")
        print("[RUNNER] Run this file inside Isaac Script Editor:")
        print('exec(open("/home/yoonsik/cobot3_ws/isaacpjt/M0609/coord_check_active_stage_runner.py").read())')
        return

    try:
        result_json, prim_query, output_json = configure_env()
    except RuntimeError as exc:
        print("[RUNNER]", exc)
        return

    print("[RUNNER] result json :", result_json)
    print("[RUNNER] prim query  :", prim_query)
    print("[RUNNER] output json :", output_json)
    print("[RUNNER] coord_check :", COORD_CHECK_PATH)

    sys.argv = [str(COORD_CHECK_PATH)]
    try:
        runpy.run_path(str(COORD_CHECK_PATH), run_name="__main__")
    except SystemExit as exc:
        code = 0 if exc.code is None else int(exc.code)
        print("[RUNNER] coord_check exit code:", code)


if __name__ == "__main__":
    main()
