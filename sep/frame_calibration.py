"""Prepare V4 actor-visible camera and pixel-frame metadata without copying RGB."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


CAMERA_KEYS = ("camera_position_world_m", "camera_rotation_world_from_camera",
               "camera_intrinsics", "camera_id")
VERSION = "rendered_frame_actor_camera_calibration_v4"


def _camera_metadata(evaluator: dict[str, Any]) -> dict[str, Any]:
    missing = set(CAMERA_KEYS) - set(evaluator)
    if missing:
        raise ValueError(f"rendered camera metadata missing {sorted(missing)}")
    return {key: evaluator[key] for key in CAMERA_KEYS}


def _absolute_image(root: Path, value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("image paths must be non-empty strings")
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    # abspath is lexical normalization only; do not resolve or require local files.
    absolute = Path(os.path.abspath(path))
    try:
        absolute.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"actor image path escapes source artifact: {value}") from exc
    return str(absolute)


def _pixel_frame(width: int, height: int, output_size: int = 224) -> dict[str, Any]:
    if type(width) is not int or type(height) is not int or width < 2 or height < 2:
        raise ValueError("raw camera dimensions must be integers greater than one")
    if type(output_size) is not int or output_size < 2:
        raise ValueError("model image size must be an integer greater than one")
    crop_scale = 0.9
    side_fraction = math.sqrt(crop_scale)
    x_scale = (output_size - 1) / (side_fraction * (width - 1))
    y_scale = (output_size - 1) / (side_fraction * (height - 1))
    x_offset = -((1.0 - side_fraction) / 2.0) * (width - 1) * x_scale
    y_offset = -((1.0 - side_fraction) / 2.0) * (height - 1) * y_scale
    return {
        "raw_frame": {"width_px": width, "height_px": height,
                      "coordinate_origin": "top_left", "pixel_coordinates": "continuous_centroid"},
        "model_input_frame": {"width_px": output_size, "height_px": output_size,
                               "coordinate_origin": "top_left"},
        "transform": {
            "kind": "tensorflow_center_crop_and_resize_endpoint_affine",
            "crop_area_fraction": crop_scale,
            "crop_side_fraction": side_fraction,
            "raw_to_model": {
                "u_model_px": {"scale": x_scale, "offset": x_offset},
                "v_model_px": {"scale": y_scale, "offset": y_offset},
            },
        },
    }


def prepare_camera_calibrated_records(records_path: str | Path,
                                     output_dir: str | Path) -> dict[str, Any]:
    """Write a V4 JSONL manifest referencing original images by absolute path."""
    source = Path(records_path)
    output = Path(output_dir)
    raw_bytes = source.read_bytes()
    rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    root = Path(os.path.abspath(source.parent))
    destination = output / "records.jsonl"
    if Path(os.path.abspath(destination)) == Path(os.path.abspath(source)):
        raise ValueError("V4 output must not overwrite the source records file")

    calibration_by_scene: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("record_type") == "calibration":
            calibration_by_scene.setdefault(row["scene_id"], _camera_metadata(row["evaluator_only"]))
    if not calibration_by_scene:
        raise ValueError("V4 conversion requires rendered calibration rows")

    converted = []
    for original in rows:
        row = json.loads(json.dumps(original))
        row["dataset_version"] = VERSION
        actor = row.get("actor_inputs")
        if not isinstance(actor, dict):
            converted.append(row)
            continue
        scene_id = row.get("scene_id")
        # Current-view sensor metadata is sourced from that frame's evaluator
        # camera record only; no object state, target, action or mapping fields.
        if "camera_position_world_m" in row.get("evaluator_only", {}):
            actor["camera_calibration"] = _camera_metadata(row["evaluator_only"])
        elif scene_id in calibration_by_scene and row.get("record_type") == "calibration":
            actor["camera_calibration"] = calibration_by_scene[scene_id]

        for path_key in ("rgb_path", "observed_eef_image", "passive_video_path"):
            if path_key in actor:
                actor[path_key] = _absolute_image(root, actor[path_key])
        if "transition_images" in actor:
            actor["transition_images"] = [_absolute_image(root, p) for p in actor["transition_images"]]
        if "calibration_observations" in actor:
            probes = []
            base_camera = calibration_by_scene.get(scene_id)
            for original_probe in actor["calibration_observations"]:
                probe = dict(original_probe)
                for path_key in ("rgb_before_path", "rgb_after_path"):
                    if path_key in probe:
                        probe[path_key] = _absolute_image(root, probe[path_key])
                if base_camera is not None and "rgb_before_path" in probe and "rgb_after_path" in probe:
                    # Calibration movements are all rendered at the per-scene
                    # base camera, independent of an imitation row's side-B view.
                    probe["before_camera_calibration"] = dict(base_camera)
                    probe["after_camera_calibration"] = dict(base_camera)
                probes.append(probe)
            actor["calibration_observations"] = probes

        camera = actor.get("camera_calibration")
        intrinsics = camera.get("camera_intrinsics") if isinstance(camera, dict) else None
        if isinstance(intrinsics, dict) and "width_px" in intrinsics and "height_px" in intrinsics:
            actor["pixel_coordinate_frame"] = _pixel_frame(
                int(intrinsics["width_px"]), int(intrinsics["height_px"]))
        # These are fixed renderer geometry constants, not per-example object
        # positions. Keep them identical across every V4 actor row.
        actor["toy_marker_center_heights_m"] = {
            "eef_marker_center": 0.85,
            "target_marker_center": 0.82,
            "scope": "global_rendered_fixture_constants; not general 3D reasoning",
        }
        converted.append(row)

    for original, updated in zip(rows, converted):
        if original.get("evaluator_only") != updated.get("evaluator_only"):
            raise AssertionError("V4 conversion changed evaluator labels")
    output.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        for row in converted:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    # Reuse the existing stdlib design gate so V4 preparation preserves its
    # action-to-language eligibility and cannot promote the unrelated track.
    from sep.transfer_records import build_transfer_records
    adapter_report = build_transfer_records(converted)
    if adapter_report["language_to_action_ready"]:
        raise AssertionError("V4 metadata cannot qualify language-to-action transfer")
    records_bytes = destination.read_bytes()
    report = {
        "kind": VERSION,
        "source_records_path": str(source),
        "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "records_path": str(destination),
        "records_sha256": hashlib.sha256(records_bytes).hexdigest(),
        "record_count": len(converted),
        "images_copied": False,
        "image_paths_are_lexical_absolute_paths": True,
        "per_image_camera_pose_aligned": True,
        "actor_camera_metadata_keys": list(CAMERA_KEYS),
        "actor_metadata_added": ["camera_calibration", "before_camera_calibration",
                                  "after_camera_calibration", "pixel_coordinate_frame",
                                  "toy_marker_center_heights_m"],
        "pixel_coordinates_preserved_raw": True,
        "pixel_transform": _pixel_frame(128, 128)["transform"],
        "global_toy_marker_geometry_only": True,
        "evaluator_labels_unchanged": True,
        "independent_prediction_transitions_retained": any(
            row.get("record_type") == "inverse_dynamics" for row in converted),
        "action_to_language_ready": adapter_report["action_to_language_ready"],
        "language_to_action_matching_gate": False,
        "language_to_action_ready": False,
        "positive_transfer_claim": False,
        "limits": "V4 adds declared sensor geometry and pixel-frame metadata only. Toy marker heights are fixture constants, not general 3D reasoning. Readiness does not establish transfer.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
