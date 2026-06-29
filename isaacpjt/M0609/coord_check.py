import argparse
import json
import math
import os
from pathlib import Path
import re
import time
import numpy as np
from pxr import Usd, UsdGeom, Gf

try:
    import omni.usd
except Exception:
    omni = None


ROBOT_BASE_PATH = "/World/warehouse_prj2/assemble_finish/m0609_camera/m0609/base_link"
ROBOT_BASE_PATH_ENV = "COORD_CHECK_ROBOT_BASE_PATH"
VISION_RESULT_JSON_ENV = "COORD_CHECK_RESULT_JSON"
PRIM_PATH_ENV = "COORD_CHECK_PRIM_PATH"
PRIM_QUERY_ENV = "COORD_CHECK_PRIM_QUERY"
USD_FILE_ENV = "COORD_CHECK_USD_FILE"
OUTPUT_JSON_ENV = "COORD_CHECK_OUTPUT_JSON"
MAX_MATCHES_ENV = "COORD_CHECK_MAX_MATCHES"
VISION_RESULT_DIR = Path("/home/yoonsik/cobot3_ws/isaacpjt/vision/vlm_test")
DEFAULT_OFFLINE_USD_FILE = Path("/home/yoonsik/cobot3_ws/isaacpjt/M0609/integration_first.usd")
DEFAULT_ACTIVE_STAGE_REPORTS = (
    "coord_check_doll_active_stage_result.json",
    "coord_check_teddy_bear_active_stage_result.json",
)


class StageUnavailableError(RuntimeError):
    """Raised when a normal Python process cannot access an Isaac active stage."""


class CoordCheckInputError(RuntimeError):
    """Raised when required comparison inputs are missing or unusable."""


def _np3(v):
    return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=float)


def _list3(v):
    return [float(value) for value in np.asarray(v, dtype=float).reshape(3)]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare main_vision_ver1 YOLOE world XYZ with Isaac/USD prim "
            "world bbox coordinates."
        )
    )
    parser.add_argument("--vision-result-json", default=None)
    parser.add_argument("--prim-path", default=None, help="Prim path or comma-separated prim paths.")
    parser.add_argument("--prim-query", default=None, help="Name query used to find matching prim paths.")
    parser.add_argument("--usd-file", default=None, help="Offline USD file. Omit inside Isaac active stage.")
    parser.add_argument("--output-json", default=None, help="Optional report JSON path.")
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--robot-base-path", default=None)
    parser.add_argument(
        "--summarize-report",
        default=None,
        help="Summarize an existing coord_check report JSON and exit.",
    )
    parser.add_argument(
        "--summarize-default-active-stage",
        action="store_true",
        help="Summarize the default doll/teddy active-stage reports and exit.",
    )
    parser.add_argument(
        "--wait-default-active-stage",
        action="store_true",
        help="Wait until the default doll/teddy active-stage reports are status=ok.",
    )
    parser.add_argument("--wait-timeout-sec", type=float, default=120.0)
    parser.add_argument("--wait-poll-sec", type=float, default=2.0)
    parser.add_argument(
        "--print-isaac-snippet",
        action="store_true",
        help="Print a Script Editor snippet for running the same check inside Isaac.",
    )
    args, _ = parser.parse_known_args()
    return args


def apply_cli_env(args):
    values = {
        PRIM_PATH_ENV: args.prim_path,
        PRIM_QUERY_ENV: args.prim_query,
        OUTPUT_JSON_ENV: args.output_json,
        ROBOT_BASE_PATH_ENV: args.robot_base_path,
    }
    for key, value in values.items():
        if value is not None:
            os.environ[key] = str(value)
    if args.vision_result_json is not None:
        os.environ[VISION_RESULT_JSON_ENV] = str(
            Path(args.vision_result_json).expanduser().resolve()
        )
    if args.usd_file is not None:
        os.environ[USD_FILE_ENV] = str(Path(args.usd_file).expanduser().resolve())
    if args.max_matches is not None:
        os.environ[MAX_MATCHES_ENV] = str(args.max_matches)


def get_robot_base_path():
    return os.environ.get(ROBOT_BASE_PATH_ENV, ROBOT_BASE_PATH).strip()


def output_report_path():
    output = os.environ.get(OUTPUT_JSON_ENV, "").strip()
    if not output:
        return None

    output_path = Path(output).expanduser()
    if not output_path.is_absolute():
        output_path = VISION_RESULT_DIR / output_path
    return output_path


def stage_unavailable_report_path(output_path: Path) -> Path:
    return output_path.with_name(
        f"{output_path.stem}_stage_unavailable{output_path.suffix or '.json'}"
    )


def resolve_existing_report_path(path_text: str | Path) -> Path:
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    if cwd_path.is_file():
        return cwd_path
    vlm_test_path = VISION_RESULT_DIR / path
    if vlm_test_path.is_file():
        return vlm_test_path
    return cwd_path


def quat_wxyz_to_rpy(q_wxyz, degrees=True):
    w, x, y, z = [float(v) for v in q_wxyz]

    norm = math.sqrt(w*w + x*x + y*y + z*z)
    if norm < 1e-12:
        raise RuntimeError("Invalid quaternion")

    w /= norm
    x /= norm
    y /= norm
    z /= norm

    # roll, X
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # pitch, Y
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    # yaw, Z
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    rpy = np.array([roll, pitch, yaw], dtype=float)

    if degrees:
        rpy = np.degrees(rpy)

    return rpy


def get_stage():
    usd_file = os.environ.get(USD_FILE_ENV, "").strip()
    if usd_file:
        stage_path = Path(usd_file).expanduser()
        stage = Usd.Stage.Open(str(stage_path))
        if stage is None:
            raise RuntimeError(f"USD file open failed: {stage_path}")
        return stage

    if omni is None:
        raise StageUnavailableError(
            "No Isaac/Omniverse active stage is available in this Python process. "
            "Run this script inside Isaac's Script Editor/Python environment, or pass "
            "--usd-file <scene.usd> for an offline USD check."
        )

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise StageUnavailableError(
            "No Isaac/Omniverse active stage is available in this Python process. "
            "Open or load a stage in Isaac first, run this script inside Isaac's "
            "Script Editor/Python environment, or pass --usd-file <scene.usd> "
            "for an offline USD check."
        )
    return stage


def get_world_matrix(prim_path: str):
    stage = get_stage()
    prim = stage.GetPrimAtPath(prim_path)

    if not prim.IsValid():
        raise RuntimeError(f"Prim not found: {prim_path}")

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    return xform_cache.GetLocalToWorldTransform(prim)


def get_world_xyz_rpy(prim_path: str, degrees=True):
    world_mat = get_world_matrix(prim_path)

    t = world_mat.ExtractTranslation()
    xyz = _np3(t)

    q = world_mat.ExtractRotationQuat()
    imag = q.GetImaginary()
    quat_wxyz = np.array(
        [q.GetReal(), imag[0], imag[1], imag[2]],
        dtype=float,
    )

    rpy = quat_wxyz_to_rpy(quat_wxyz, degrees=degrees)

    return xyz, rpy, quat_wxyz


def world_to_frame_xyz(world_xyz, frame_prim_path: str):
    frame_world_mat = get_world_matrix(frame_prim_path)
    inv = frame_world_mat.GetInverse()

    p = Gf.Vec3d(
        float(world_xyz[0]),
        float(world_xyz[1]),
        float(world_xyz[2]),
    )

    local_p = inv.Transform(p)
    return _np3(local_p)


def frame_to_world_xyz(local_xyz, frame_prim_path: str):
    frame_world_mat = get_world_matrix(frame_prim_path)

    p = Gf.Vec3d(
        float(local_xyz[0]),
        float(local_xyz[1]),
        float(local_xyz[2]),
    )

    world_p = frame_world_mat.Transform(p)
    return _np3(world_p)


def get_world_bbox_info(prim_path: str):
    stage = get_stage()
    prim = stage.GetPrimAtPath(prim_path)

    if not prim.IsValid():
        raise RuntimeError(f"Prim not found: {prim_path}")

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
        useExtentsHint=True,
    )

    bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()

    bbox_min = _np3(bbox.GetMin())
    bbox_max = _np3(bbox.GetMax())
    bbox_invalid = (
        not np.all(np.isfinite(bbox_min))
        or not np.all(np.isfinite(bbox_max))
        or np.any(bbox_max < bbox_min)
        or np.any(np.abs(bbox_min) > 1e20)
        or np.any(np.abs(bbox_max) > 1e20)
    )
    if bbox_invalid:
        raise RuntimeError(
            f"Invalid bbox for {prim_path}. If this is an offline USD check, "
            "referenced/payload assets may be unavailable locally."
        )
    bbox_center = 0.5 * (bbox_min + bbox_max)
    bbox_size = bbox_max - bbox_min

    return {
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "bbox_center": bbox_center,
        "bbox_size": bbox_size,
        "bottom_z": float(bbox_min[2]),
    }


def _array_from_json(values):
    if values is None:
        return None
    return np.asarray(values, dtype=float).reshape(3)


def find_latest_vision_result_json():
    explicit = os.environ.get(VISION_RESULT_JSON_ENV, "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() else None

    candidates = sorted(VISION_RESULT_DIR.glob("main_vision_ver1*_result.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_vision_world_result():
    result_path = find_latest_vision_result_json()
    if result_path is None:
        return None, None

    with result_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    selected = payload.get("selected_result")
    if not selected:
        return result_path, None

    predicted = _array_from_json(
        selected.get("predicted_object_world_xyz_m")
        or payload.get("predicted_object_world_xyz_m")
    )
    predicted_calibrated = _array_from_json(
        selected.get("predicted_object_world_xyz_m_calibrated")
        or payload.get("predicted_object_world_xyz_m_calibrated")
    )
    detection = selected.get("selected_detection") or {}
    estimate_mode = selected.get("estimate_mode") or payload.get("estimate_mode")
    estimate = (
        selected.get("surface_slice_estimate")
        or selected.get("bbox_center_estimate")
        or {}
    )
    calibration = selected.get("camera_world_calibration") or payload.get("camera_world_calibration")
    return result_path, {
        "payload": payload,
        "predicted_world": predicted,
        "predicted_world_calibrated": predicted_calibrated,
        "detection": detection,
        "estimate": estimate,
        "estimate_mode": estimate_mode,
        "camera_world_calibration": calibration,
    }


def _safe_list3(values):
    if values is None:
        return None
    try:
        return _list3(values)
    except Exception:
        return None


def _load_vision_payload_for_summary(result_path, vision):
    if vision is not None:
        return vision.get("payload") or {}
    if result_path is None:
        return {}
    try:
        return json.loads(Path(result_path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def vision_summary_fields(result_path, vision):
    payload = _load_vision_payload_for_summary(result_path, vision)
    selected = payload.get("selected_result") or {}
    detection = selected.get("selected_detection") or {}
    predicted = None
    if vision is not None:
        predicted = vision.get("predicted_world")
    if predicted is None:
        predicted = selected.get("predicted_object_world_xyz_m")
    if predicted is None:
        predicted = payload.get("predicted_object_world_xyz_m")
    predicted_calibrated = None
    if vision is not None:
        predicted_calibrated = vision.get("predicted_world_calibrated")
    if predicted_calibrated is None:
        predicted_calibrated = selected.get("predicted_object_world_xyz_m_calibrated")
    if predicted_calibrated is None:
        predicted_calibrated = payload.get("predicted_object_world_xyz_m_calibrated")

    label = None
    if vision is not None:
        label = vision.get("detection", {}).get("label")
    if not label:
        label = detection.get("label") or payload.get("selected_label")

    detections = payload.get("detections") or []
    detection_count = payload.get("detection_count")
    if detection_count is None:
        detection_count = len(detections)

    return {
        "vision_result_status": payload.get("status"),
        "vision_detection_count": int(detection_count),
        "vision_selected_label": label,
        "vision_estimate_mode": selected.get("estimate_mode") or payload.get("estimate_mode"),
        "vision_predicted_world_xyz_m": _safe_list3(predicted),
        "vision_predicted_world_xyz_m_calibrated": _safe_list3(predicted_calibrated),
    }


def _split_env_list(value: str):
    return [item.strip() for item in value.split(",") if item.strip()]


def _query_tokens(value: str):
    return re.findall(r"[a-z0-9]+", value.lower())


def _path_matches_query(path_text: str, query: str):
    tokens = _query_tokens(query)
    haystack = path_text.lower()
    return bool(tokens) and all(token in haystack for token in tokens)


def _max_matches():
    raw = os.environ.get(MAX_MATCHES_ENV, "").strip()
    if not raw:
        return 10
    try:
        return max(1, int(raw))
    except ValueError:
        print(f"[WARN] {MAX_MATCHES_ENV} 값이 정수가 아닙니다. 기본값 10을 사용합니다.")
        return 10


def _vision_label_query():
    _, vision = load_vision_world_result()
    if vision is None:
        return None
    label = vision["detection"].get("label")
    return str(label) if label else None


def find_matching_prim_paths(stage, queries, max_matches=10):
    matches = []
    seen = set()
    for prim in stage.Traverse():
        path_text = str(prim.GetPath())
        if path_text in seen:
            continue
        if any(_path_matches_query(path_text, query) for query in queries):
            seen.add(path_text)
            matches.append(path_text)
            if len(matches) >= max_matches:
                break
    return matches


def get_target_prim_paths():
    explicit = os.environ.get(PRIM_PATH_ENV, "").strip()
    if explicit:
        return _split_env_list(explicit)

    stage = get_stage()

    if omni is not None and not os.environ.get(USD_FILE_ENV, "").strip():
        selection = list(omni.usd.get_context().get_selection().get_selected_prim_paths())
        if selection:
            return selection

    query_text = os.environ.get(PRIM_QUERY_ENV, "").strip()
    queries = _split_env_list(query_text)
    if not queries:
        label_query = _vision_label_query()
        if label_query:
            queries = [label_query]

    if queries:
        matches = find_matching_prim_paths(stage, queries, max_matches=_max_matches())
        if matches:
            print(f"[INFO] prim query {queries} -> {len(matches)} candidate(s)")
            return matches
        print(f"[WARN] prim query {queries} 에 맞는 prim을 찾지 못했습니다.")

    if omni is None:
        raise CoordCheckInputError(
            f"No selected prim is available outside Isaac. Set {PRIM_PATH_ENV}=<prim path> "
            f"or {PRIM_QUERY_ENV}=<name query>."
        )

    return []


def print_vision_comparison(prim_path: str, prim_xyz, bbox=None):
    result_path, vision = load_vision_world_result()
    if result_path is None:
        print("[VISION] 비교할 result json이 없습니다.")
        print(f"[VISION] 필요하면 {VISION_RESULT_JSON_ENV}=<json path> 를 지정하세요.")
        return None

    print("[VISION] result json       :", result_path)
    if vision is None:
        print("[VISION] selected_result가 없습니다. YOLOE detection부터 확인하세요.")
        return None

    predicted = vision["predicted_world"]
    predicted_calibrated = vision.get("predicted_world_calibrated")
    detection = vision["detection"]
    estimate = vision["estimate"]
    estimate_mode = vision.get("estimate_mode")
    calibration = vision.get("camera_world_calibration") or {}
    if predicted is None:
        print("[VISION] predicted_object_world_xyz_m이 없습니다.")
        return None

    prim_xyz = np.asarray(prim_xyz, dtype=float).reshape(3)
    xyz_delta = predicted - prim_xyz
    xyz_offset = prim_xyz - predicted
    calibrated_delta = None
    calibrated_offset = None
    if predicted_calibrated is not None:
        predicted_calibrated = np.asarray(predicted_calibrated, dtype=float).reshape(3)
        calibrated_delta = predicted_calibrated - prim_xyz
        calibrated_offset = prim_xyz - predicted_calibrated
    bbox_center = None
    bbox_delta = None
    bbox_offset = None
    if bbox is not None:
        bbox_center = np.asarray(bbox["bbox_center"], dtype=float).reshape(3)
        bbox_delta = predicted - bbox_center
        bbox_offset = bbox_center - predicted

    print("[VISION] label/conf        :", detection.get("label"), detection.get("confidence"))
    print("[VISION] estimate mode     :", estimate_mode)
    if estimate_mode == "surface-slice" or "pick_world_xyz_m" in estimate:
        print("[VISION] surface uv        :", np.round(estimate.get("pick_image_uv", []), 3))
        print("[VISION] max world z [m]   :", estimate.get("max_world_z_m"))
        print("[VISION] slice count       :", estimate.get("surface_slice_point_count"))
        print("[VISION] valid mask count  :", estimate.get("valid_mask_point_count"))
    else:
        print("[VISION] bbox center uv    :", np.round(estimate.get("bbox_center_uv", []), 3))
        print("[VISION] depth [m]         :", estimate.get("depth_m"))
    print("[VISION] predicted world   :", np.round(predicted, 6))
    print("[VISION] delta vs prim xyz :", np.round(xyz_delta, 6), "norm=", round(float(np.linalg.norm(xyz_delta)), 6))
    if predicted_calibrated is not None:
        print("[VISION] calib world       :", np.round(predicted_calibrated, 6))
        print(
            "[VISION] calib vs prim xyz :",
            np.round(calibrated_delta, 6),
            "norm=",
            round(float(np.linalg.norm(calibrated_delta)), 6),
        )
        print(
            "[VISION] calib cam xyz     :",
            np.round(
                (calibration.get("calibrated_camera_pose_world") or {}).get("xyz_m", []),
                6,
            ),
        )
        print(
            "[VISION] cam trans delta   :",
            np.round(calibration.get("translation_delta_m", []), 6),
        )
    if bbox_delta is not None:
        print("[VISION] delta vs bbox ctr :", np.round(bbox_delta, 6), "norm=", round(float(np.linalg.norm(bbox_delta)), 6))
    print("[VISION] offset to prim xyz:", np.round(xyz_offset, 6))
    if calibrated_offset is not None:
        print("[VISION] calib offset prim :", np.round(calibrated_offset, 6))
    if bbox_offset is not None:
        print("[VISION] offset to bbox ctr:", np.round(bbox_offset, 6))
    print("[VISION] prim compared     :", prim_path)
    return {
        "vision_result_json": str(result_path),
        "prim_path": prim_path,
        "validation_target": "prim_translation",
        "vision_estimate_mode": estimate_mode,
        "vision_label": detection.get("label"),
        "vision_confidence": detection.get("confidence"),
        "bbox_center_uv": estimate.get("bbox_center_uv"),
        "depth_m": estimate.get("depth_m"),
        "surface_pick_image_uv": estimate.get("pick_image_uv"),
        "max_world_z_m": estimate.get("max_world_z_m"),
        "slice_tolerance_m": estimate.get("slice_tolerance_m"),
        "surface_slice_point_count": estimate.get("surface_slice_point_count"),
        "valid_mask_point_count": estimate.get("valid_mask_point_count"),
        "predicted_world_xyz_m": _list3(predicted),
        "predicted_world_xyz_m_calibrated": (
            _list3(predicted_calibrated) if predicted_calibrated is not None else None
        ),
        "prim_world_xyz_m": _list3(prim_xyz),
        "prim_bbox_center_world_xyz_m": _list3(bbox_center) if bbox_center is not None else None,
        "delta_vs_validation_target_xyz_m": _list3(xyz_delta),
        "delta_vs_validation_target_norm_m": float(np.linalg.norm(xyz_delta)),
        "delta_vs_prim_xyz_m_calibrated": (
            _list3(calibrated_delta) if calibrated_delta is not None else None
        ),
        "delta_vs_prim_xyz_norm_m_calibrated": (
            float(np.linalg.norm(calibrated_delta)) if calibrated_delta is not None else None
        ),
        "delta_vs_prim_bbox_center_xyz_m": _list3(bbox_delta) if bbox_delta is not None else None,
        "delta_vs_prim_bbox_center_norm_m": (
            float(np.linalg.norm(bbox_delta)) if bbox_delta is not None else None
        ),
        "delta_vs_prim_xyz_m": _list3(xyz_delta),
        "delta_vs_prim_xyz_norm_m": float(np.linalg.norm(xyz_delta)),
        "recommended_world_offset_to_bbox_center_xyz_m": (
            _list3(bbox_offset) if bbox_offset is not None else None
        ),
        "recommended_world_offset_to_prim_xyz_m": _list3(xyz_offset),
        "recommended_world_offset_to_prim_xyz_m_calibrated": (
            _list3(calibrated_offset) if calibrated_offset is not None else None
        ),
        "camera_pose_world_calibrated_from_reference_xyz_m": (
            _safe_list3((calibration.get("calibrated_camera_pose_world") or {}).get("xyz_m"))
            if calibration
            else None
        ),
        "camera_to_world_translation_delta_m": (
            _safe_list3(calibration.get("translation_delta_m")) if calibration else None
        ),
        "camera_to_world_calibration_residual_norm_m": (
            calibration.get("residual_norm_m") if calibration else None
        ),
    }


def get_best_vision_match(reports):
    candidates = []
    for report in reports:
        comparison = report.get("vision_comparison")
        if not comparison:
            continue
        norm = None
        for key in (
            "delta_vs_validation_target_norm_m",
            "delta_vs_prim_xyz_norm_m",
            "delta_vs_prim_bbox_center_norm_m",
        ):
            value = comparison.get(key)
            if value is not None:
                norm = value
                break
        if norm is None:
            continue
        candidates.append((float(norm), comparison))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def print_best_vision_match(reports):
    best = get_best_vision_match(reports)
    if best is None:
        print("[VISION] best match        : unavailable")
        return None

    print("[VISION] best match        :", best["prim_path"])
    print("[VISION] validation target :", best.get("validation_target", "prim_translation"))
    print("[VISION] estimate mode     :", best.get("vision_estimate_mode"))
    print(
        "[VISION] best prim delta   :",
        np.round(best["delta_vs_prim_xyz_m"], 6),
        "norm=",
        round(float(best["delta_vs_prim_xyz_norm_m"]), 6),
    )
    if best.get("delta_vs_prim_bbox_center_xyz_m") is not None:
        print(
            "[VISION] best bbox delta   :",
            np.round(best["delta_vs_prim_bbox_center_xyz_m"], 6),
            "norm=",
            round(float(best["delta_vs_prim_bbox_center_norm_m"]), 6),
        )
    if best.get("recommended_world_offset_to_bbox_center_xyz_m") is not None:
        print(
            "[VISION] best bbox offset  :",
            np.round(best["recommended_world_offset_to_bbox_center_xyz_m"], 6),
        )
    return best


def print_selected_prim_pose():
    selection = get_target_prim_paths()

    if not selection:
        print("[WARN] 선택된 prim이 없습니다.")
        print(f"[WARN] 또는 {PRIM_PATH_ENV}=<prim path> 를 지정하세요.")
        return []

    reports = []
    for prim_path in selection:
        print("=" * 80)
        print("prim path               :", prim_path)
        try:
            xyz, rpy, quat = get_world_xyz_rpy(prim_path, degrees=True)
        except Exception as exc:
            print("[ERROR] prim transform check failed:", exc)
            reports.append(
                {
                    "prim_path": prim_path,
                    "error": str(exc),
                }
            )
            print("=" * 80)
            continue

        bbox = None
        bbox_error = None
        try:
            bbox = get_world_bbox_info(prim_path)
        except Exception as exc:
            bbox_error = str(exc)
            print("[WARN] bbox check failed :", exc)

        print(f"world xyz [m]           : x={xyz[0]:.6f}, y={xyz[1]:.6f}, z={xyz[2]:.6f}")
        print(f"world rpy [deg]         : roll={rpy[0]:.6f}, pitch={rpy[1]:.6f}, yaw={rpy[2]:.6f}")
        print(f"quat wxyz               : w={quat[0]:.6f}, x={quat[1]:.6f}, y={quat[2]:.6f}, z={quat[3]:.6f}")
        if bbox is not None:
            print("bbox center world [m]   :", np.round(bbox["bbox_center"], 6))
            print("bbox min world [m]      :", np.round(bbox["bbox_min"], 6))
            print("bbox max world [m]      :", np.round(bbox["bbox_max"], 6))
            print("bbox size [m]           :", np.round(bbox["bbox_size"], 6))
            print("bbox bottom z [m]       :", round(bbox["bottom_z"], 6))
        comparison = print_vision_comparison(prim_path, xyz, bbox)
        report = {
            "prim_path": prim_path,
            "prim_world_xyz_m": _list3(xyz),
            "prim_world_rpy_deg": _list3(rpy),
            "prim_quat_wxyz": _list3(quat[:3]) + [float(quat[3])],
            "bbox_center_world_xyz_m": _list3(bbox["bbox_center"]) if bbox is not None else None,
            "bbox_min_world_xyz_m": _list3(bbox["bbox_min"]) if bbox is not None else None,
            "bbox_max_world_xyz_m": _list3(bbox["bbox_max"]) if bbox is not None else None,
            "bbox_size_m": _list3(bbox["bbox_size"]) if bbox is not None else None,
            "bbox_bottom_z_m": float(bbox["bottom_z"]) if bbox is not None else None,
            "bbox_error": bbox_error,
            "vision_comparison": comparison,
        }

        try:
            robot_base_path = get_robot_base_path()
            get_world_matrix(robot_base_path)
            local_xyz = world_to_frame_xyz(xyz, robot_base_path)
            local_bbox_center = world_to_frame_xyz(bbox["bbox_center"], robot_base_path)

            print("robot-base local xyz    :", np.round(local_xyz, 6))
            print("robot-base local bbox   :", np.round(local_bbox_center, 6))
            report["robot_base_path"] = robot_base_path
            report["robot_base_local_xyz_m"] = _list3(local_xyz)
            report["robot_base_local_bbox_center_m"] = _list3(local_bbox_center)
        except Exception as exc:
            print("[WARN] robot-base local 변환 실패:", exc)

        reports.append(report)
        print("=" * 80)
    return reports


def save_reports_if_requested(reports):
    output_path = output_report_path()
    if output_path is None:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_match = get_best_vision_match(reports)
    result_path, vision = load_vision_world_result()
    vision_summary = vision_summary_fields(result_path, vision)
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "ok" if best_match is not None else "no_best_match",
        "vision_result_json_env": os.environ.get(VISION_RESULT_JSON_ENV),
        "vision_result_json": str(result_path) if result_path is not None else None,
        "prim_path_env": os.environ.get(PRIM_PATH_ENV),
        "prim_query_env": os.environ.get(PRIM_QUERY_ENV),
        "usd_file_env": os.environ.get(USD_FILE_ENV),
        "max_matches_env": os.environ.get(MAX_MATCHES_ENV),
        "robot_base_path_env": os.environ.get(ROBOT_BASE_PATH_ENV),
        "robot_base_path_default": ROBOT_BASE_PATH,
        "best_match": best_match,
        "reports": reports,
    }
    payload.update(vision_summary)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VISION] comparison json saved:", output_path)
    return output_path


def save_error_report_if_requested(status: str, error: Exception | str):
    output_path = output_report_path()
    if output_path is None:
        return None

    result_path, vision = load_vision_world_result()
    vision_summary = vision_summary_fields(result_path, vision)
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": status,
        "error": str(error),
        "vision_result_json_env": os.environ.get(VISION_RESULT_JSON_ENV),
        "vision_result_json": str(result_path) if result_path is not None else None,
        "prim_path_env": os.environ.get(PRIM_PATH_ENV),
        "prim_query_env": os.environ.get(PRIM_QUERY_ENV),
        "usd_file_env": os.environ.get(USD_FILE_ENV),
        "output_json_env": os.environ.get(OUTPUT_JSON_ENV),
        "reports": [],
        "best_match": None,
    }
    payload.update(vision_summary)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VISION] error report saved:", output_path)
    return output_path


def summarize_report(report_path_text):
    report_path = resolve_existing_report_path(report_path_text)
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    status = payload.get("status") or ("ok" if payload.get("best_match") else "unknown")
    print("[REPORT] path   :", report_path)
    print("[REPORT] status :", status)
    if "vision_result_status" in payload:
        print("[REPORT] vision status:", payload.get("vision_result_status"))
    if "vision_detection_count" in payload:
        print("[REPORT] vision detections:", payload.get("vision_detection_count"))
    if "vision_estimate_mode" in payload:
        print("[REPORT] estimate mode:", payload.get("vision_estimate_mode"))

    if status == "stage_unavailable":
        print("[REPORT] note   : this is not an active-stage comparison result.")
        print("[REPORT] error  :", payload.get("error"))
        print("[REPORT] vision :", payload.get("vision_result_json"))
        print("[REPORT] label  :", payload.get("vision_selected_label"))
        print("[REPORT] world  :", payload.get("vision_predicted_world_xyz_m"))
        print(
            "[REPORT] action : run coord_check_active_stage_batch.py inside Isaac Script Editor."
        )
        for hint in payload.get("hints") or []:
            print("[HINT]", hint)
        return 2

    best = payload.get("best_match")
    if not best:
        print("[REPORT] best_match: unavailable")
        if payload.get("error"):
            print("[REPORT] error:", payload.get("error"))
        reports = payload.get("reports") or []
        error_count = sum(1 for report in reports if report.get("error"))
        print("[REPORT] reports:", len(reports), "errors:", error_count)
        for report in reports[:5]:
            if report.get("error"):
                print("[REPORT] error:", report.get("prim_path"), report.get("error"))
        return 1

    print("[REPORT] best prim :", best.get("prim_path"))
    print("[REPORT] target    :", best.get("validation_target", "prim_translation"))
    print("[REPORT] mode      :", best.get("vision_estimate_mode"))
    print("[REPORT] label/conf:", best.get("vision_label"), best.get("vision_confidence"))
    print("[REPORT] predicted :", np.round(best.get("predicted_world_xyz_m"), 6))
    if best.get("predicted_world_xyz_m_calibrated") is not None:
        print("[REPORT] calib pred:", np.round(best.get("predicted_world_xyz_m_calibrated"), 6))
    print("[REPORT] prim xyz  :", np.round(best.get("prim_world_xyz_m"), 6))
    if best.get("camera_pose_world_calibrated_from_reference_xyz_m") is not None:
        print(
            "[REPORT] calib cam :",
            np.round(best.get("camera_pose_world_calibrated_from_reference_xyz_m"), 6),
        )
    if best.get("camera_to_world_translation_delta_m") is not None:
        print("[REPORT] cam delta :", np.round(best.get("camera_to_world_translation_delta_m"), 6))
    if best.get("max_world_z_m") is not None:
        print("[REPORT] max z     :", best.get("max_world_z_m"))
    if best.get("surface_slice_point_count") is not None:
        print("[REPORT] slice pts :", best.get("surface_slice_point_count"))
    if best.get("prim_bbox_center_world_xyz_m") is not None:
        print("[REPORT] bbox ctr  :", np.round(best.get("prim_bbox_center_world_xyz_m"), 6))
    if best.get("delta_vs_prim_xyz_m") is not None:
        print(
            "[REPORT] prim delta:",
            np.round(best.get("delta_vs_prim_xyz_m"), 6),
            "norm=",
            round(float(best.get("delta_vs_prim_xyz_norm_m")), 6),
        )
    if best.get("delta_vs_prim_xyz_m_calibrated") is not None:
        print(
            "[REPORT] calib delta:",
            np.round(best.get("delta_vs_prim_xyz_m_calibrated"), 6),
            "norm=",
            round(float(best.get("delta_vs_prim_xyz_norm_m_calibrated")), 6),
        )
    if best.get("delta_vs_prim_bbox_center_xyz_m") is not None:
        print(
            "[REPORT] bbox delta:",
            np.round(best.get("delta_vs_prim_bbox_center_xyz_m"), 6),
            "norm=",
            round(float(best.get("delta_vs_prim_bbox_center_norm_m")), 6),
        )
    print("[REPORT] prim offset:", np.round(best.get("recommended_world_offset_to_prim_xyz_m"), 6))
    if best.get("recommended_world_offset_to_prim_xyz_m_calibrated") is not None:
        print(
            "[REPORT] calib off :",
            np.round(best.get("recommended_world_offset_to_prim_xyz_m_calibrated"), 6),
        )
    return 0


def report_is_ok(report_path_text):
    report_path = resolve_existing_report_path(report_path_text)
    if not report_path.is_file():
        return False
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return payload.get("status") == "ok" and bool(payload.get("best_match"))


def summarize_report_set(report_names=DEFAULT_ACTIVE_STAGE_REPORTS):
    exit_code = 0
    for index, report_name in enumerate(report_names):
        if index:
            print("=" * 80)
        report_path = resolve_existing_report_path(report_name)
        if not report_path.is_file():
            print("[REPORT] path   :", report_path)
            print("[REPORT] status : missing")
            exit_code = max(exit_code, 1)
            continue
        exit_code = max(exit_code, summarize_report(report_path))
    return exit_code


def wait_report_set(
    report_names=DEFAULT_ACTIVE_STAGE_REPORTS,
    timeout_sec=120.0,
    poll_sec=2.0,
):
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    poll = max(0.2, float(poll_sec))
    while True:
        if all(report_is_ok(name) for name in report_names):
            print("[REPORT] all default active-stage reports are status=ok")
            return summarize_report_set(report_names)
        if time.monotonic() >= deadline:
            print("[REPORT] wait timeout; latest report status:")
            return summarize_report_set(report_names)
        time.sleep(poll)


def stage_unavailable_hints():
    hints = [
        "일반 터미널의 python3는 현재 열려 있는 Isaac/Omniverse stage에 붙을 수 없습니다.",
        "정확한 active-stage bbox 비교는 Isaac Script Editor 또는 Isaac Python 안에서 실행해야 합니다.",
        "터미널에서 오프라인 USD를 검사하려면 --usd-file <scene.usd>를 함께 넘기세요.",
    ]
    if DEFAULT_OFFLINE_USD_FILE.is_file():
        hints.append(
            "오프라인 예시: --usd-file "
            f"{DEFAULT_OFFLINE_USD_FILE}"
        )
    hints.append(
        "단, offline USD는 remote/payload asset이 로컬에서 안 열리면 bbox가 invalid일 수 있습니다."
    )
    return hints


def build_isaac_script_editor_snippet():
    lines = ["import os"]
    for env_name in (
        VISION_RESULT_JSON_ENV,
        PRIM_PATH_ENV,
        PRIM_QUERY_ENV,
        OUTPUT_JSON_ENV,
        MAX_MATCHES_ENV,
        ROBOT_BASE_PATH_ENV,
    ):
        value = os.environ.get(env_name, "")
        if value:
            lines.append(f"os.environ[{json.dumps(env_name)}] = {json.dumps(value)}")

    usd_file = os.environ.get(USD_FILE_ENV, "")
    if usd_file:
        lines.append(f"os.environ[{json.dumps(USD_FILE_ENV)}] = {json.dumps(usd_file)}")
    else:
        lines.append(f"os.environ.pop({json.dumps(USD_FILE_ENV)}, None)")

    lines.append('exec(open("/home/yoonsik/cobot3_ws/isaacpjt/M0609/coord_check.py").read())')
    return "\n".join(lines)


def print_isaac_script_editor_snippet():
    print(build_isaac_script_editor_snippet())


def print_stage_unavailable_help(exc):
    print("[ERROR]", exc)
    for hint in stage_unavailable_hints():
        print("[HINT]", hint)
    print("[HINT] Isaac Script Editor 예시:")
    print_isaac_script_editor_snippet()


def save_stage_unavailable_report(exc):
    output_path = output_report_path()
    if output_path is None:
        return None
    output_path = stage_unavailable_report_path(output_path)

    result_path, vision = load_vision_world_result()
    vision_summary = vision_summary_fields(result_path, vision)
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "stage_unavailable",
        "error": str(exc),
        "hints": stage_unavailable_hints(),
        "vision_result_json_env": os.environ.get(VISION_RESULT_JSON_ENV),
        "vision_result_json": str(result_path) if result_path is not None else None,
        "prim_path_env": os.environ.get(PRIM_PATH_ENV),
        "prim_query_env": os.environ.get(PRIM_QUERY_ENV),
        "usd_file_env": os.environ.get(USD_FILE_ENV),
        "output_json_env": os.environ.get(OUTPUT_JSON_ENV),
        "reports": [],
        "best_match": None,
    }
    payload.update(vision_summary)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VISION] stage-unavailable report saved:", output_path)
    return output_path


def main():
    args = parse_args()
    if args.summarize_report:
        return summarize_report(args.summarize_report)
    if args.summarize_default_active_stage:
        return summarize_report_set()
    if args.wait_default_active_stage:
        return wait_report_set(
            timeout_sec=args.wait_timeout_sec,
            poll_sec=args.wait_poll_sec,
        )
    apply_cli_env(args)
    if args.print_isaac_snippet:
        print_isaac_script_editor_snippet()
        return 0
    try:
        reports = print_selected_prim_pose()
    except StageUnavailableError as exc:
        print_stage_unavailable_help(exc)
        save_stage_unavailable_report(exc)
        return 2
    except CoordCheckInputError as exc:
        print("[ERROR]", exc)
        save_error_report_if_requested("input_error", exc)
        return 2
    print_best_vision_match(reports)
    save_reports_if_requested(reports)
    if reports and all(report.get("error") for report in reports):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
