#!/usr/bin/env python3
"""Run doll and teddy_bear coord checks from inside Isaac's active stage.

Paste into Isaac Script Editor:

exec(open("/home/yoonsik/cobot3_ws/isaacpjt/M0609/coord_check_active_stage_batch.py").read())
"""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys


ROOT = Path("/home/yoonsik/cobot3_ws")
M0609_DIR = ROOT / "isaacpjt" / "M0609"
VISION_RESULT_DIR = ROOT / "isaacpjt" / "vision" / "vlm_test"
COORD_CHECK_PATH = M0609_DIR / "coord_check.py"

CHECKS = [
    {
        "label": "doll",
        "vision_result": VISION_RESULT_DIR / "main_vision_ver1_latest_doll_yforward_result.json",
        "prim_query": "doll",
        "output_json": "coord_check_doll_active_stage_result.json",
    },
    {
        "label": "teddy_bear",
        "vision_result": VISION_RESULT_DIR / "main_vision_ver1_latest_teddy_bear_image_center_yforward_result.json",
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


def _run_one(check: dict[str, object]) -> int:
    result_path = Path(check["vision_result"])
    if not result_path.is_file():
        print("[BATCH] missing vision result:", result_path)
        return 3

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


main()
