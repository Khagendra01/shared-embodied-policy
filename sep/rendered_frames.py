"""Record schema and analytic checks for the remotely rendered camera-frame set.

The renderer lives in ``scripts/render_frames.py``.  This module deliberately
uses only the standard library so the local data contract is testable without
installing MuJoCo, LIBERO, or a machine-learning stack.
"""
from __future__ import annotations

import math
from typing import Iterable


def rotate_xy(vector: Iterable[float], angle_rad: float) -> tuple[float, float]:
    x, y = vector
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return c * x - s * y, s * x + c * y


def world_to_camera_xy(vector: Iterable[float], yaw_rad: float) -> tuple[float, float]:
    """Top-down planar rotation helper, for analytic unit tests only."""
    return rotate_xy(vector, -yaw_rad)


def project_world_point(point_world: Iterable[float], camera_position_world: Iterable[float],
                        camera_rotation_world_from_camera: Iterable[Iterable[float]],
                        intrinsics: dict) -> tuple[float, float, float]:
    """Project a world point through the actual camera extrinsics and intrinsics.

    MuJoCo camera coordinates look along -Z, with +X right and +Y up.
    Returned pixel coordinates use image origin at the top-left.
    """
    point = list(map(float, point_world))
    origin = list(map(float, camera_position_world))
    rotation = [list(map(float, row)) for row in camera_rotation_world_from_camera]
    world_delta = [point[i] - origin[i] for i in range(3)]
    # MuJoCo cam_xmat is camera-to-world: its columns are camera right/up/back
    # expressed in world coordinates. Transform world deltas with R transpose.
    camera = [sum(rotation[r][c] * world_delta[r] for r in range(3)) for c in range(3)]
    depth = -camera[2]
    if depth <= 0:
        raise ValueError("world point is behind the camera")
    u = intrinsics["cx_px"] + intrinsics["fx_px"] * camera[0] / depth
    v = intrinsics["cy_px"] - intrinsics["fy_px"] * camera[1] / depth
    return u, v, depth


def camera_intrinsics(width: int, height: int, fovy_deg: float) -> dict:
    if width <= 0 or height <= 0 or not 0 < fovy_deg < 180:
        raise ValueError("invalid camera dimensions or field of view")
    fy = height / (2.0 * math.tan(math.radians(fovy_deg) / 2.0))
    return {"model": "pinhole", "fx_px": round(fy, 6), "fy_px": round(fy, 6),
            "cx_px": width / 2.0, "cy_px": height / 2.0,
            "width_px": width, "height_px": height, "fovy_deg": fovy_deg}


def expected_device_command(displacement_base_m: Iterable[float], signs: dict[str, int]) -> dict:
    x, y = displacement_base_m
    return {"x": round(float(x) * signs["x"], 6),
            "y": round(float(y) * signs["y"], 6)}


def validate_rendered_records(rows: list[dict]) -> None:
    """Raise ValueError on record/pair leakage or analytic-label inconsistencies."""
    if not rows:
        raise ValueError("dataset has no records")
    actor_forbidden = {"device_sign_mapping", "action_label_device_axes_m",
                       "action_command_device_axes_m", "target_world_position_m",
                       "target_relation_qa", "caption"}
    family_splits: dict[str, str] = {}
    pairs: dict[str, list[dict]] = {}
    for row in rows:
        if row["record_type"] not in {"imitation", "forward_dynamics", "inverse_dynamics",
                                      "calibration", "action_label_shuffled"}:
            raise ValueError("unknown record type")
        previous = family_splits.setdefault(row["scene_family"], row["split"])
        if previous != row["split"]:
            raise ValueError("scene family leaks across splits")
        actor = row["actor_inputs"]
        if actor_forbidden.intersection(actor):
            raise ValueError("evaluator label leaked into actor inputs")
        if row["record_type"] == "imitation":
            pairs.setdefault(row["pair_id"], []).append(row)
    for pair in pairs.values():
        if len(pair) != 2 or {r["pair_side"] for r in pair} != {"a", "b"}:
            raise ValueError("each intervention pair must have exactly two sides")
        a, b = pair
        ea, eb = a["evaluator_only"], b["evaluator_only"]
        if a["condition"] == "camera_only":
            if ea["eef_world_position_m"] != eb["eef_world_position_m"] or \
                    ea["target_world_position_m"] != eb["target_world_position_m"] or \
                    ea["camera_yaw_rad"] == eb["camera_yaw_rad"] or \
                    ea["camera_position_world_m"] == eb["camera_position_world_m"] or \
                    ea["camera_rotation_world_from_camera"] == eb["camera_rotation_world_from_camera"]:
                raise ValueError("camera-only intervention changed a world state or not camera")
        elif a["condition"] == "target_only":
            if ea["camera_yaw_rad"] != eb["camera_yaw_rad"] or \
                    ea["camera_position_world_m"] != eb["camera_position_world_m"] or \
                    ea["camera_rotation_world_from_camera"] != eb["camera_rotation_world_from_camera"] or \
                    ea["eef_world_position_m"] != eb["eef_world_position_m"] or \
                    ea["target_world_position_m"] == eb["target_world_position_m"]:
                raise ValueError("target-only intervention changed camera/eef or not target")
