"""Controlled record adapter for the rendered inverse-dynamics pilot.

This is a numeric marker experiment, not robot imitation or a physical transfer
result. Calibration observations are explicit state-and-image evidence; they
are not a visual-only input condition.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path


CAMERA_FIELDS = ("camera_position_world_m", "camera_rotation_world_from_camera",
                 "camera_intrinsics", "camera_id")


def _v4_image_metadata(actor: dict, image_camera_calibrations: list[dict] | None = None) -> dict:
    """Pass only V4 sensor/frame metadata through to an adapted actor example."""
    camera = actor.get("camera_calibration")
    if not isinstance(camera, dict) or not set(CAMERA_FIELDS).issubset(camera):
        return {}
    selected = image_camera_calibrations or [camera]
    safe_cameras = [{key: item[key] for key in CAMERA_FIELDS if key in item}
                    for item in selected]
    result = {"image_camera_calibrations": safe_cameras}
    for key in ("pixel_coordinate_frame", "toy_marker_center_heights_m"):
        if key in actor:
            result[key] = actor[key]
    return result


def build_transfer_records(rows: list[dict], seed: int = 7) -> dict:
    probes = []
    questions = []
    goal_readouts = []
    independent = any(row["record_type"] == "inverse_dynamics" for row in rows)
    independent_splits = {row["split"] for row in rows
                          if row["record_type"] == "inverse_dynamics"}
    for row in rows:
        if row["record_type"] == "inverse_dynamics":
            evidence = row["evaluator_only"]
            command = evidence["numerical_command_device_axes_m"]
            for index, axis in enumerate(["x", "y"]):
                if abs(evidence["observed_displacement_robot_base_m"][index] -
                       command[axis] * evidence["device_sign_mapping"][axis]) > 1e-6:
                    raise ValueError("Independent transition contradicts device mapping")
            probes.append({"record_id": row["record_id"], "scene_id": row["scene_id"],
                "scene_family": row["scene_family"], "device_id": row["device_id"],
                "split": row["split"], "condition": "independent_transition",
                "actor_inputs": {"images": row["actor_inputs"]["transition_images"],
                    "calibration_observations": row["actor_inputs"]["calibration_observations"],
                    **_v4_image_metadata(row["actor_inputs"], [
                        row["actor_inputs"].get("camera_calibration", {})] *
                        len(row["actor_inputs"]["transition_images"])),
                    "instruction": "Infer the numeric device command from this observed marker transition, in meters."},
                "targets": {"command_m": [command["x"], command["y"]],
                            "observed_pixel_delta": evidence["observed_pixel_delta"]}})
        elif row["record_type"] == "calibration" and not independent:
            index = int(row["pair_side"])
            history = row["actor_inputs"]["calibration_observations"]
            if not 0 <= index < len(history):
                raise ValueError("Calibration index does not identify a recorded probe")
            probe = history[index]
            if probe["command_numeric_device_axes_m"] != row["actor_inputs"]["command_numeric_device_axes_m"]:
                raise ValueError("Mismatched calibration row and numeric command")
            before, after = probe["eef_before_position_robot_base_xy_m"], probe["eef_after_position_robot_base_xy_m"]
            command = probe["command_numeric_device_axes_m"]
            displacement = [after[i] - before[i] for i in range(2)]
            mapping = row["evaluator_only"]["device_sign_mapping"]
            for i, axis in enumerate(["x", "y"]):
                if abs(displacement[i] - command[axis] * mapping[axis]) > 1e-6:
                    raise ValueError("Numeric probe contradicts recorded device mapping")
            probes.append({"record_id": row["record_id"], "scene_id": row["scene_id"],
                           "scene_family": row["scene_family"], "device_id": row["device_id"],
                           "split": row["split"], "condition": "calibration",
                           "actor_inputs": {"images": [probe["rgb_before_path"], probe["rgb_after_path"]],
                                            "calibration_observations": [
                                                {key: value for key, value in other.items()
                                                 if key in {"command_numeric_device_axes_m",
                                                            "eef_before_position_robot_base_xy_m",
                                                            "eef_after_position_robot_base_xy_m",
                                                            "before_camera_calibration",
                                                            "after_camera_calibration"}}
                                                for j, other in enumerate(history) if j != index],
                                            "camera_calibration": probe["camera_calibration"],
                                            **_v4_image_metadata(row["actor_inputs"], [
                                                probe.get("before_camera_calibration",
                                                          row["actor_inputs"].get("camera_calibration", {})),
                                                probe.get("after_camera_calibration",
                                                          row["actor_inputs"].get("camera_calibration", {}))]),
                                            "instruction": "Infer the numeric device command from this observed marker transition, in meters."},
                           "targets": {"command_m": [command["x"], command["y"]],
                                       "observed_pixel_delta": [probe["eef_after_pixel_xy"][i] - probe["eef_before_pixel_xy"][i] for i in range(2)]}})
        elif row["record_type"] == "imitation":
            action_label = row["evaluator_only"]["action_label_device_axes_m"]
            goal_readouts.append({"record_id": f"{row['record_id']}-goal-readout",
                "scene_id": row["scene_id"], "scene_family": row["scene_family"],
                "device_id": row["device_id"], "split": row["split"],
                "actor_inputs": {"images": [row["actor_inputs"]["rgb_path"]] * 2,
                    "calibration_observations": row["actor_inputs"]["calibration_observations"],
                    **_v4_image_metadata(row["actor_inputs"],
                                        [row["actor_inputs"].get("camera_calibration", {})] * 2),
                    "instruction": "Move the marker to the target; predict the numeric device command in meters."},
                "targets": {"command_m": [action_label["x"], action_label["y"]]}})
            if row["condition"] != "camera_only" or row["pair_side"] != "a":
                continue
            target = row["evaluator_only"]["required_robot_base_displacement_m"]
            partner = next((other for other in rows if other["record_type"] == "imitation"
                            and other["pair_id"] == row["pair_id"] and other["pair_side"] == "b"), None)
            if partner is None:
                raise ValueError("Missing camera-only intervention partner")
            for axis in [0, 1]:
                label = "A" if target[axis] > 0 else "B"
                actor = {"images": [row["actor_inputs"]["rgb_path"], partner["actor_inputs"]["rgb_path"]],
                         "calibration_observations": row["actor_inputs"]["calibration_observations"],
                         **_v4_image_metadata(row["actor_inputs"], [
                             row["actor_inputs"].get("camera_calibration", {}),
                             partner["actor_inputs"].get("camera_calibration", {})]),
                         "instruction": f"In robot-base coordinates, is the required {'x' if axis == 0 else 'y'} displacement positive (A) or negative (B)? Reply A or B."}
                questions.append({"record_id": f"{row['record_id']}-axis{axis}",
                                  "scene_id": row["scene_id"], "scene_family": row["scene_family"],
                                  "device_id": row["device_id"], "split": row["split"],
                                  "actor_inputs": actor, "targets": {"answer": label},
                                  "evaluator_only": {"required_base_displacement_m": target,
                                                     "axis": axis}})
    irrelevant_questions = []
    answers = [row["targets"]["answer"] for row in questions if row["split"] == "dev"]
    for index, (question, answer) in enumerate(zip(
            [row for row in questions if row["split"] == "dev"], answers)):
        left, right = ((2, 4) if answer == "A" else (2, 3))
        irrelevant_questions.append({"record_id": f"irrelevant-arithmetic-{index:04d}",
            "scene_id": question["scene_id"], "scene_family": question["scene_family"],
            "device_id": question["device_id"], "split": "dev",
            "actor_inputs": {**question["actor_inputs"],
                "instruction": f"Is {left} + {right} even (A) or odd (B)? Reply A or B."},
            "targets": {"answer": answer}})
    groups = defaultdict(list)
    for probe in probes:
        groups[(probe["split"], probe["scene_family"], probe["device_id"])].append(probe)
    shuffled = []
    for group in groups.values():
        if len(group) != 4 or len({tuple(row["targets"]["command_m"]) for row in group}) != 4:
            raise ValueError("Need all four distinct probes per device")
        labels = [row["targets"]["command_m"] for row in group]
        for index, row in enumerate(group):
            shuffled.append({**row, "targets": {"command_m": labels[(index + 1) % 4]}})
    # Discovery is the motor-training set. Separate dev scene families supply
    # language training; test families remain evaluation-only in both tracks.
    arms = {
        "intact_inverse_dynamics": [r for r in probes if r["split"] == "discovery"],
        "matched_passive_pixel_dynamics": [
            {**r, "actor_inputs": {**r["actor_inputs"], "instruction": "Describe the observed marker displacement in image pixels."},
             "targets": {"observed_pixel_delta": r["targets"]["observed_pixel_delta"]}}
            for r in probes if r["split"] == "discovery"],
        "shuffled_inverse_dynamics": [r for r in shuffled if r["split"] == "discovery"],
        "relevant_language_train": [r for r in questions if r["split"] == "dev"],
        "irrelevant_language_train": irrelevant_questions,
        "language_test": [r for r in questions if r["split"] == "test"],
        "inverse_dynamics_test": [r for r in probes if r["split"] == "test"],
        "goal_readout_discovery": [r for r in goal_readouts if r["split"] == "discovery"],
        "goal_readout_dev": [r for r in goal_readouts if r["split"] == "dev"],
        "goal_readout_test": [r for r in goal_readouts if r["split"] == "test"],
    }
    motor_scenes = {r["scene_id"] for r in arms["intact_inverse_dynamics"]}
    language_scenes = {r["scene_id"] for r in arms["relevant_language_train"]}
    if motor_scenes & language_scenes:
        raise ValueError("Motor and relevant-language training scenes overlap")
    context_groups = defaultdict(list)
    for probe in probes:
        context = {key: value for key, value in probe["actor_inputs"].items() if key != "images"}
        context_groups[json.dumps(context, sort_keys=True)].append(probe["targets"]["command_m"])
    squared_residuals = []
    for targets in context_groups.values():
        mean = [sum(target[axis] for target in targets) / len(targets) for axis in range(2)]
        squared_residuals.extend((target[axis] - mean[axis]) ** 2 for target in targets for axis in range(2))
    context_only_floor = math.sqrt(sum(squared_residuals) / len(squared_residuals)) if squared_residuals else 0.
    # Readiness requires a complete minimal pilot design: independent motor
    # transitions in discovery and test, every motor-training control arm, and
    # held-out language QA. Calibration-only fixtures remain useful to test
    # the adapter, but cannot authorize action-to-language training.
    action_to_language_ready = all((
        "discovery" in independent_splits,
        "test" in independent_splits,
        bool(arms["intact_inverse_dynamics"]),
        bool(arms["matched_passive_pixel_dynamics"]),
        bool(arms["shuffled_inverse_dynamics"]),
        bool(arms["inverse_dynamics_test"]),
        bool(arms["language_test"]),
    ))
    return {"kind": "rendered_numeric_inverse_dynamics_pilot", "arms": arms,
            "counts": {key: len(value) for key, value in arms.items()},
            "action_to_language_ready": action_to_language_ready,
            "independent_prediction_transitions": independent,
            "context_only_empirical_rmse_floor_m": context_only_floor,
            "language_to_action_ready": False,
            "remaining_requirements": ["Language-to-action readiness: A/B format is matched, but token counts, difficulty, and compute are not",
                                       "Matched measured training compute and repeated seeds"],
            "language_control": {"format_matched": True, "answer_marginals_matched": True,
                                 "token_counts_matched": False, "difficulty_matched": False,
                                 "compute_matched": False},
            "interpretation": "Inverse dynamics is distinct from imitation. No learned transfer result. Calibration is state-and-image evidence, not visual-only."}


def write_transfer_records(records_path: str, output_path: str) -> dict:
    rows = [json.loads(line) for line in Path(records_path).open() if line.strip()]
    report = build_transfer_records(rows)
    Path(output_path).write_text(json.dumps(report, indent=2) + "\n")
    return report
