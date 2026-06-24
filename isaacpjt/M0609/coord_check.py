import math
import numpy as np
import omni.usd
from pxr import Usd, UsdGeom, Gf


ROBOT_BASE_PATH = "/World/warehouse_prj2/assemble_finish/m0609_camera/m0609/base_link"


def _np3(v):
    return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=float)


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


def get_world_matrix(prim_path: str):
    stage = omni.usd.get_context().get_stage()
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
    stage = omni.usd.get_context().get_stage()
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
    bbox_center = 0.5 * (bbox_min + bbox_max)
    bbox_size = bbox_max - bbox_min

    return {
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "bbox_center": bbox_center,
        "bbox_size": bbox_size,
        "bottom_z": float(bbox_min[2]),
    }


def print_selected_prim_pose():
    selection = omni.usd.get_context().get_selection().get_selected_prim_paths()

    if not selection:
        print("[WARN] 선택된 prim이 없습니다.")
        return

    for prim_path in selection:
        xyz, rpy, quat = get_world_xyz_rpy(prim_path, degrees=True)
        bbox = get_world_bbox_info(prim_path)

        print("=" * 80)
        print("prim path               :", prim_path)
        print(f"world xyz [m]           : x={xyz[0]:.6f}, y={xyz[1]:.6f}, z={xyz[2]:.6f}")
        print(f"world rpy [deg]         : roll={rpy[0]:.6f}, pitch={rpy[1]:.6f}, yaw={rpy[2]:.6f}")
        print(f"quat wxyz               : w={quat[0]:.6f}, x={quat[1]:.6f}, y={quat[2]:.6f}, z={quat[3]:.6f}")
        print("bbox center world [m]   :", np.round(bbox["bbox_center"], 6))
        print("bbox min world [m]      :", np.round(bbox["bbox_min"], 6))
        print("bbox max world [m]      :", np.round(bbox["bbox_max"], 6))
        print("bbox size [m]           :", np.round(bbox["bbox_size"], 6))
        print("bbox bottom z [m]       :", round(bbox["bottom_z"], 6))

        try:
            local_xyz = world_to_frame_xyz(xyz, ROBOT_BASE_PATH)
            local_bbox_center = world_to_frame_xyz(bbox["bbox_center"], ROBOT_BASE_PATH)

            print("robot-base local xyz    :", np.round(local_xyz, 6))
            print("robot-base local bbox   :", np.round(local_bbox_center, 6))
        except Exception as exc:
            print("[WARN] robot-base local 변환 실패:", exc)

        print("=" * 80)


print_selected_prim_pose()
