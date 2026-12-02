"""Synthetic analytic camera-frame fixture (not training data or rendered images)."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


def rotate2(vector: Iterable[float], angle_rad: float) -> tuple[float, float]:
    """Rotate an (x, y) vector counter-clockwise by angle_rad."""
    x, y = vector
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return (c * x - s * y, s * x + c * y)


def world_to_image(displacement_m: Iterable[float], camera_yaw_rad: float) -> tuple[float, float]:
    return rotate2(displacement_m, -camera_yaw_rad)


def image_to_world(displacement_m: Iterable[float], camera_yaw_rad: float) -> tuple[float, float]:
    return rotate2(displacement_m, camera_yaw_rad)


def _vec(values: Iterable[float]) -> list[float]:
    return [round(float(x), 6) for x in values]


def _splits(families: list[str], seed: int) -> dict[str, str]:
    shuffled = sorted(families)
    random.Random(seed).shuffle(shuffled)
    names = ("discovery", "dev", "test")
    return {family: names[i % 3] for i, family in enumerate(shuffled)}


def generate_frame_dataset(seed: int = 7, families: int = 6, scenes_per_family: int = 2):
    """Return deterministic records and manifest; geometry is synthetic and analytic."""
    if families < 3 or scenes_per_family < 1:
        raise ValueError("need at least three families and one scene per family")
    rng = random.Random(seed)
    family_names = [f"family-{i:02d}" for i in range(families)]
    family_split = _splits(family_names, seed)
    records: list[dict] = []
    shuffled_changed = Counter()

    for family in family_names:
        for scene_idx in range(scenes_per_family):
            scene = f"{family}-scene-{scene_idx:02d}"
            split = family_split[family]
            # Mapping is stable within a uniquely named synthetic device.
            device = f"device-{scene}"
            signs = {axis: rng.choice((-1, 1)) for axis in ("x", "y")}
            base_yaw = rng.choice((-30, -15, 0, 15, 30))
            scene_rows = []
            for epoch, correction in ((0, 0), (1, rng.choice((-10, -5, 5, 10)))):
                for condition in ("camera_only", "target_only"):
                    # Camera-only changes yaw with fixed gripper/base and target positions.
                    # Target-only changes target position with fixed camera and gripper.
                    if condition == "camera_only":
                        gripper_pos = (0.08 + 0.03 * epoch, -0.03 + 0.02 * epoch)
                        target_pos = (0.14 + 0.02 * epoch, 0.06)
                        cases = [("a", base_yaw, gripper_pos, target_pos),
                                 ("b", base_yaw + 20, gripper_pos, target_pos)]
                    else:
                        gripper_pos = (0.0, 0.0)
                        cases = [("a", base_yaw, gripper_pos, (0.14 + 0.02 * epoch, 0.06)),
                                 ("b", base_yaw, gripper_pos, (0.06, 0.14 + 0.02 * epoch))]
                    pair_id = f"{scene}-{condition}-e{epoch}"
                    for side, yaw_deg, gripper_world, target_world in cases:
                        effective_yaw = math.radians(yaw_deg + correction)
                        required = (target_world[0] - gripper_world[0],
                                    target_world[1] - gripper_world[1])
                        image_delta = world_to_image(required, effective_yaw)
                        command = (signs["x"] * required[0], signs["y"] * required[1])
                        action_label = {"x": round(command[0], 6), "y": round(command[1], 6)}
                        language = "Move the object toward the marked goal."
                        irrelevant = "Describe the object in the nearby area."
                        actor = {
                            "goal_language": language,
                            "matched_irrelevant_language": irrelevant,
                            "visual_input": None,
                            "input_status": "no_rendered_image_available",
                        }
                        evaluator = {
                            "device_sign_mapping": signs,
                            "camera_yaw_deg": yaw_deg,
                            "camera_calibration_yaw_deg": correction,
                            "camera_yaw_calibrated_deg": yaw_deg + correction,
                            "gripper_world_position_m": _vec(gripper_world),
                            "target_world_position_m": _vec(target_world),
                            "robot_base_displacement_m": _vec(gripper_world),
                            "required_robot_base_displacement_m": _vec(required),
                            "relative_target_displacement_m": _vec(required),
                            "image_frame_displacement_m": _vec(image_delta),
                            "action_command_device_axes_m": action_label,
                            "action_label_device_axes_m": action_label,
                            "observed_robot_displacement_world_m": _vec(required),
                            "calibration_epoch": epoch,
                            "calibration_transition": epoch == 1,
                        }
                        shared = {"scene_id": scene, "scene_family": family, "split": split,
                                  "device_id": device, "condition": condition,
                                  "pair_id": pair_id, "pair_side": side,
                                  "unit": "meter", "geometry": "analytic_2d_fixture"}
                        mimic = {**shared, "record_type": "imitation", "actor_inputs": actor,
                                 "evaluator_only": evaluator}
                        scene_rows.append(mimic)
                        records.append(mimic)
                        records.append({**shared, "record_type": "forward_dynamics",
                                        "actor_inputs": {"action_command_device_axes_m": action_label},
                                        "evaluator_only": {**evaluator,
                                            "target_next_image_displacement_m": _vec(image_delta)},
                                        "task_direction": "action_to_next_state"})
                        records.append({**shared, "record_type": "inverse_dynamics",
                                        "actor_inputs": {"image_frame_displacement_m": _vec(image_delta),
                                            "camera_yaw_calibrated_deg": yaw_deg + correction},
                                        "evaluator_only": {**evaluator,
                                            "target_world_displacement_m": _vec(required),
                                            "target_action_device_axes_m": action_label},
                                        "task_direction": "inverse_camera_calibration_and_action"})

            # Shuffle action labels across calibration epochs inside this scene,
            # condition, device, and split. The duplicated pair labels preserve
            # marginals while epoch-dependent actions make the negative control nontrivial.
            for condition in ("camera_only", "target_only"):
                group = [r for r in scene_rows if r["condition"] == condition]
                labels = [r["evaluator_only"]["action_label_device_axes_m"] for r in group]
                shuffled = labels[2:] + labels[:2]
                for row, shuffled_label in zip(group, shuffled):
                    evaluator = dict(row["evaluator_only"])
                    evaluator["action_label_device_axes_m"] = shuffled_label
                    record = {k: v for k, v in row.items() if k != "evaluator_only"}
                    record["record_type"] = "action_label_shuffled"
                    record["evaluator_only"] = evaluator
                    records.append(record)
                    if shuffled_label != row["evaluator_only"]["action_label_device_axes_m"]:
                        shuffled_changed[f"{split}:{condition}"] += 1

    split_families: dict[str, set[str]] = defaultdict(set)
    split_scenes: dict[str, set[str]] = defaultdict(set)
    counts = Counter()
    for row in records:
        split_families[row["split"]].add(row["scene_family"])
        split_scenes[row["split"]].add(row["scene_id"])
        counts[f"{row['split']}:{row['record_type']}"] += 1
    manifest = {
        "kind": "synthetic_analytic_geometry_fixture",
        "interpretation": "not learned transfer evidence; not rendered images",
        "train_eligible": False,
        "limitations": ["No pixels or renderer", "Analytic 2-D geometry only",
                        "Evaluator targets and mappings are excluded from actor_inputs"],
        "seed": seed, "families": families, "scenes_per_family": scenes_per_family,
        "split_by_scene_family": {k: sorted(split_families.get(k, set()))
                                  for k in ("discovery", "dev", "test")},
        "scene_ids_by_split": {k: sorted(split_scenes.get(k, set()))
                               for k in ("discovery", "dev", "test")},
        "counts": dict(sorted(counts.items())),
        "shuffle_changed_fraction": {k: v / max(1, counts[k.split(":")[0] + ":imitation"] // 2)
                                     for k, v in sorted(shuffled_changed.items())},
        "record_count": len(records),
        "units": {"displacements": "meter", "camera_yaw": "degree"},
    }
    return records, manifest


def write_frame_dataset(output_dir: str | Path, seed: int = 7, families: int = 6,
                        scenes_per_family: int = 2) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, manifest = generate_frame_dataset(seed, families, scenes_per_family)
    with (output / "examples.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
    return manifest
