"""Build a bounded privileged-correction distillation comparison.

The builder admits records only after a successful evaluator-only qualification
has been replayed from its worker slip trace and strict terminal verification
agrees at the same final physical step. This is a repair/distillation
comparison, not causal-state collection or efficacy evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row at {path}:{line_no} must be an object")
            rows.append(row)
    return rows


def _compose_dataset_rows(base_rows: list[dict], correction_rows: list[dict],
                          teacher_count: int, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Return correction, demonstration, and the shared label-blind anchors."""
    if type(teacher_count) is not int or teacher_count <= 0:
        raise ValueError("teacher_count must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    train_workers = [row for row in base_rows
                     if row.get("split") == "train" and row.get("role") == "worker"]
    if 2 * teacher_count > len(train_workers):
        raise ValueError("need at least twice the teacher count in original train workers")
    ordered = sorted(train_workers, key=lambda row: (
        str(row.get("episode_id", "")), int(row.get("timestep", -1))))
    selected = random.Random(seed).sample(ordered, 2 * teacher_count)
    anchors, demonstration_control = selected[:teacher_count], selected[teacher_count:]
    retained = [row for row in base_rows if not (
        row.get("split") == "train" and row.get("role") == "worker")]
    correction = retained + anchors + correction_rows
    demonstration = retained + anchors + demonstration_control
    for name, rows in (("correction", correction), ("demonstration", demonstration)):
        keys = [(row.get("episode_id"), row.get("timestep"), row.get("role"))
                for row in rows if row.get("role") in {"worker", "supervisor"}]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{name} dataset contains duplicate episode/timestep/role rows")
    return correction, demonstration, anchors


def _validate_qualification(report: dict[str, Any]) -> dict[str, Any]:
    if report.get("result", {}).get("success") is not True:
        raise ValueError("qualification result must have success=true")
    if report.get("teacher_state_access") != "evaluator_only":
        raise ValueError("qualification must be evaluator-only; policy-teacher qualifications are rejected")
    if report.get("source_initial_proprio_matches") is not True:
        raise ValueError("qualification initial proprio hash must match the source pilot")
    fault = report.get("source_fault")
    if (not isinstance(fault, dict) or fault.get("fault_valid") is not True or
            fault.get("teleport") is not False or fault.get("held_before") is not True or
            fault.get("held_after") is not False):
        raise ValueError("qualification must contain the validated physical source fault")
    if report.get("no_reset_at_takeover") is not True or report.get("no_new_fault_at_takeover") is not True:
        raise ValueError("qualification must continue from the source worker fault without reset or new fault")
    return fault


def _proprio(obs: dict) -> list[float]:
    import numpy as np
    from experiments.robot.libero.libero_utils import quat2axisangle
    result = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                             obs["robot0_gripper_qpos"]]).astype(float).tolist()
    if len(result) != 8 or any(not math.isfinite(float(value)) for value in result):
        raise ValueError("replayed actor proprio must contain eight finite values")
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def _count_roles(rows: list[dict]) -> dict[str, dict[str, int]]:
    counts = {split: {} for split in ("train", "dev", "test")}
    for row in rows:
        split, role = row.get("split"), row.get("role")
        if split in counts and isinstance(role, str):
            counts[split][role] = counts[split].get(role, 0) + 1
    return counts


def build_correction_records(qualification_dir: str, base_records_path: str,
                             output_dir: str, seed: int = 7) -> dict[str, Any]:
    """Replay and admit a qualified teacher correction as a train-only worker set.

    The policy prefix and terminal settling are replayed for state fidelity but
    never become worker targets. Two matched datasets share N original train
    worker anchors; one adds N correction chunks, the other N disjoint original
    demonstration controls sampled without using labels.
    """
    import numpy as np
    import imageio.v3 as imageio
    from PIL import Image
    from experiments.robot.openvla_utils import resize_image_for_policy
    from sep.actor_history import ACTOR_HISTORY_VERSION
    from sep.cup_env import CupToTrayEnv, layout_family_id, task_spec as make_task_spec
    from sep.correction_pilot import post_fault_prefix
    from sep.demonstrations import cup_normalization, normalize_controller_action
    from sep.history_runtime import RobotActorHistory
    from sep.terminal_verification import verify_terminal_placement

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    qualification_root = Path(qualification_dir)
    qualification_report_path = qualification_root / "report.json"
    teacher_actions_path = qualification_root / "teacher-actions.jsonl"
    qualification_bytes = qualification_report_path.read_bytes()
    qualification = json.loads(qualification_bytes)
    fault = _validate_qualification(qualification)
    if not teacher_actions_path.is_file():
        raise ValueError("successful qualification must include teacher-actions.jsonl")
    teacher_bytes = teacher_actions_path.read_bytes()
    teacher_actions = [json.loads(line) for line in teacher_bytes.splitlines() if line.strip()]
    if not teacher_actions or qualification.get("teacher_action_count") != len(teacher_actions):
        raise ValueError("teacher action count is empty or disagrees with qualification")
    result_meta = qualification["result"]
    terminal_meta = result_meta.get("terminal_verification")
    if not isinstance(terminal_meta, dict) or terminal_meta.get("success") is not True:
        raise ValueError("qualification must include a successful strict terminal verification")
    terminal_trace = terminal_meta.get("trace")
    if (not isinstance(terminal_trace, list) or len(terminal_trace) != 20 or
            any(event.get("action_source") != "terminal_verification" for event in terminal_trace)):
        raise ValueError("qualification terminal trace must contain exactly 20 verification actions")
    if any(event.get("bddl_success") is not True or event.get("gripper_open") is not True or
           event.get("gripper_mug_contact") is not False for event in terminal_trace[-5:]):
        raise ValueError("qualification final five terminal states do not satisfy the released-goal predicate")

    pilot_path = Path(qualification.get("source_pilot", ""))
    if not pilot_path.is_absolute():
        pilot_path = qualification_root / pilot_path
    if not pilot_path.is_dir():
        raise ValueError("qualification source pilot directory is unavailable")
    pilot_report_path = pilot_path / "report.json"
    pilot_report = json.loads(pilot_report_path.read_text(encoding="utf-8"))
    selected_episodes = [episode for episode in pilot_report.get("episodes", [])
                         if episode.get("mode") == "worker_only" and
                         episode.get("family") == "train" and
                         episode.get("condition") == "recoverable_slip"]
    if len(selected_episodes) != 1:
        raise ValueError("source pilot must contain exactly one training worker slip episode")
    source_episode = selected_episodes[0]
    trace_path = Path(source_episode["trace_path"])
    if not trace_path.is_absolute():
        trace_path = pilot_path / trace_path
    trace_bytes = trace_path.read_bytes()
    trace = [json.loads(line) for line in trace_bytes.splitlines() if line.strip()]
    if hashlib.sha256(trace_bytes).hexdigest() != qualification.get("source_trace_sha256"):
        raise ValueError("qualification source trace hash does not match pilot trace")
    prefix, parsed_fault = post_fault_prefix(trace)
    if parsed_fault != fault:
        raise ValueError("qualification source fault disagrees with pilot trace")
    if len(prefix) != fault.get("step") or len(prefix) + len(teacher_actions) + 20 != result_meta.get("steps"):
        raise ValueError("qualification physical-step accounting is inconsistent")
    if result_meta.get("start_step") != len(prefix) or result_meta.get("steps_used") != len(teacher_actions) + 20:
        raise ValueError("qualification start/used-step accounting is inconsistent")
    expected_teacher_start = len(prefix)
    for index, row in enumerate(teacher_actions):
        action = row.get("action")
        if (row.get("step") != expected_teacher_start + index or
                row.get("action_source") != "expert" or
                not isinstance(action, list) or len(action) != 7 or
                any(not math.isfinite(float(value)) or abs(float(value)) > 1.000001
                    for value in action)):
            raise ValueError("teacher actions must be contiguous, expert-sourced, finite OSC vectors")

    base_path = Path(base_records_path)
    base_manifest_path = base_path.parent / "manifest.json"
    base_manifest_bytes = base_manifest_path.read_bytes()
    base_manifest = json.loads(base_manifest_bytes)
    if (base_manifest.get("kind") != "custom_cup_expert_collection" or
            base_manifest.get("history_steps") != 8 or base_manifest.get("num_images") != 4):
        raise ValueError("base dataset must be the eight-step, four-image cup collection")
    if base_manifest.get("train_eligible") is not True:
        raise ValueError("base collection must pass its physical collection gate")
    base_rows_bytes = base_path.read_bytes()
    base_rows = [json.loads(line) for line in base_rows_bytes.splitlines() if line.strip()]
    normalization_path = base_path.parent / "normalization.json"
    base_normalization_path = base_path.parent / "base-normalization.json"
    if not base_normalization_path.is_file():
        raise ValueError("base collection is missing base-normalization.json")
    normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
    normalization_key = base_manifest.get("normalization_key")
    if normalization_key not in normalization or normalization_key != "cup_controller_bounds_v1":
        raise ValueError("base normalization key is missing or unexpected")
    action_stats = normalization[normalization_key]["action"]
    control = cup_normalization()
    if action_stats != control["action"]:
        raise ValueError("base controller bounds differ from the declared cup normalization")

    # abspath keeps mounted-volume path spellings such as /data/... intact;
    # resolve() can rewrite them to a container-internal volume target.
    output_root = Path(os.path.abspath(output_dir))
    final_paths = [output_root / "correction", output_root / "demonstration"]
    if any(path.exists() for path in final_paths):
        raise FileExistsError("correction or demonstration output already exists")
    camera_model = source_episode.get("camera_model", pilot_report.get("camera_model", "pan_both_v1"))
    if base_manifest.get("camera_model") != camera_model:
        raise ValueError("source pilot and base collection camera models must match")
    family, scene_seed = "train", int(source_episode["seed"])
    episode_id = f"cup-train-seed{scene_seed}-privileged-correction"
    episode_dir = output_root / "correction" / "episodes" / episode_id
    replay_task_spec = make_task_spec(family, scene_seed, "recoverable_slip",
                                      camera_model=camera_model)
    task_language = replay_task_spec["task_language"]
    expected_layout = layout_family_id(replay_task_spec)

    env = CupToTrayEnv(family, scene_seed, "recoverable_slip", resolution=256,
                       camera_model=camera_model)
    history = RobotActorHistory()
    pending_records: list[dict] = []
    pending_assets: dict[Path, np.ndarray] = {}
    try:
        if env.spec != replay_task_spec:
            raise ValueError("simulator task spec differs from the registered source family/seed/camera")
        obs = env.reset(seed=scene_seed, condition="recoverable_slip")
        history.observe(env.steps, obs)
        env._rollout_max_steps = 500
        initial_proprio_hash = None
        for source_action in prefix:
            action = source_action.get("executed_action")
            if not isinstance(action, list) or len(action) != 7:
                raise ValueError("source prefix contains an invalid physical action")
            history.action(env.steps, action)
            obs, *_ = env.step(action)
            history.observe(env.steps, obs)
            if env.steps == 30:
                env._initial_cup_z = float(env._position("red_coffee_mug_1")[2])
                initial_proprio_hash = hashlib.sha256(json.dumps(
                    _proprio(obs), separators=(",", ":")).encode("utf-8")).hexdigest()
        if initial_proprio_hash != source_episode.get("initial_actor_proprio_sha256"):
            raise ValueError("source-prefix replay initial actor proprio hash mismatch")
        if env.steps != len(prefix) or env._is_held():
            raise ValueError("source prefix did not reproduce the physical dropped-cup state")

        def store_asset(step: int, camera: str, pixels: np.ndarray) -> str:
            filename = f"{step:04d}-{camera}_path.png"
            final_path = episode_dir / filename
            prior = pending_assets.get(final_path)
            pixels = np.asarray(pixels)
            if prior is not None and not np.array_equal(prior, pixels):
                raise ValueError("repeated history asset differs at the same physical step")
            pending_assets[final_path] = pixels.copy()
            return str(final_path)

        for teacher_index, teacher_row in enumerate(teacher_actions):
            if teacher_index % 8 == 0 and len(teacher_actions) - teacher_index >= 8:
                step = env.steps
                actor_obs = env._actor_observation()
                current_primary = resize_image_for_policy(
                    np.asarray(actor_obs["agentview_image"])[::-1, ::-1], 224)
                current_wrist = resize_image_for_policy(
                    np.asarray(actor_obs["robot0_eye_in_hand_image"])[::-1, ::-1], 224)
                image_path = store_asset(step, "image", current_primary)
                wrist_path = store_asset(step, "wrist_image", current_wrist)
                current_proprio = _proprio(actor_obs)
                history_item = history.inputs(step)
                past_primary, past_wrist = history_item.pop("_images")
                history_step = step - history_item["physical_steps_ago"]
                past_primary_path = store_asset(history_step, "image", np.asarray(past_primary))
                past_wrist_path = store_asset(history_step, "wrist_image", np.asarray(past_wrist))
                history_json = {"version": ACTOR_HISTORY_VERSION,
                    "physical_steps_ago": history_item["physical_steps_ago"],
                    "image_path": past_primary_path, "wrist_image_path": past_wrist_path,
                    "proprio": list(history_item["proprio"]),
                    "recent_controller_actions": [list(action) for action in
                                                   history_item["recent_controller_actions"]]}
                if history_json["physical_steps_ago"] != 8 or len(history_json["recent_controller_actions"]) != 8:
                    raise ValueError("teacher record history is not a complete causal eight-step window")
                target_actions = [row["action"] for row in teacher_actions[teacher_index:teacher_index + 8]]
                normalized_actions = [normalize_controller_action(action, action_stats)
                                      for action in target_actions]
                pending_records.append({
                    "episode_id": episode_id, "family_id": expected_layout,
                    "split": "train", "timestep": step,
                    "image_path": image_path, "wrist_image_path": wrist_path,
                    "proprio": current_proprio,
                    "instruction": task_language,
                    "image_preprocessing": "libero_180deg_then_upstream_jpeg_lanczos_224",
                    "actor_history": history_json,
                    "role": "worker", "source": "on_policy_privileged_expert_correction",
                    "action_source": "expert", "controller_actions": target_actions,
                    "normalized_actions": normalized_actions,
                    "action_units": "normalized_dataset", "normalization_key": normalization_key,
                })

            action = teacher_row["action"]
            history.action(env.steps, action)
            obs, *_ = env.step(action)
            history.observe(env.steps, obs)
        terminal_frames = []

        class _HistoryTrackingEnv:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def __getattr__(self, name):
                return getattr(self.wrapped, name)

            def step(self, action):
                history.action(self.wrapped.steps, action)
                result = self.wrapped.step(action)
                history.observe(self.wrapped.steps, result[0])
                return result

        verification = verify_terminal_placement(
            _HistoryTrackingEnv(env), obs, terminal_frames, max_steps=500,
            settle_steps=20, required_consecutive=5)
        if verification["success"] is not True:
            raise ValueError("replayed privileged teacher failed strict terminal verification")
        final_steps = env.steps
        if final_steps != result_meta.get("steps") or verification["steps"] != 20:
            raise ValueError("replayed teacher final physical step count differs from qualification")
        if not pending_records:
            raise ValueError("qualified teacher actions produced no complete eight-action chunks")
        if len(pending_records) * 8 > len(teacher_actions):
            raise ValueError("generated teacher targets exceed privileged actions")
    finally:
        env.close()

    # Validate the comparison pool before creating output files. Both datasets
    # share N label-blind anchors and receive N disjoint train worker additions.
    correction_rows, demonstration_rows, anchors = _compose_dataset_rows(
        base_rows, pending_records, len(pending_records), seed)
    layout_episode = {"episode_id": episode_id, "family": "train", "split": "train",
                      "condition": "recoverable_slip", "scene_seed": scene_seed,
                      "success": True, "steps": final_steps,
                      "task_spec": dict(env.spec),
                      "source": "qualified_privileged_correction_replay",
                      "teacher_state_access": "evaluator_only"}
    source_hashes = {
        "base_records_sha256": hashlib.sha256(base_rows_bytes).hexdigest(),
        "base_manifest_sha256": hashlib.sha256(base_manifest_bytes).hexdigest(),
        "qualification_report_sha256": hashlib.sha256(qualification_bytes).hexdigest(),
        "teacher_actions_sha256": hashlib.sha256(teacher_bytes).hexdigest(),
        "source_pilot_report_sha256": _sha256(pilot_report_path),
        "source_trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
    }
    gates = {"qualification_success": True, "evaluator_only_teacher": True,
             "source_initial_proprio_matches": True, "validated_nonteleport_fault": True,
             "source_prefix_dropped_state_replayed": True,
             "teacher_action_replay_contiguous": True,
             "strict_terminal_verification": True,
             "qualification_final_step_matches": True,
             "teacher_windows_complete": True,
             "matched_control_pool_sufficient": True}

    final_root = output_root
    final_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".correction-records-", dir=final_root.parent))
    try:
        for name, rows in (("correction", correction_rows),
                           ("demonstration", demonstration_rows)):
            dataset_dir = staging / name
            dataset_dir.mkdir(parents=True)
            _write_jsonl(dataset_dir / "records.jsonl", rows)
            shutil.copy2(normalization_path, dataset_dir / "normalization.json")
            shutil.copy2(base_normalization_path, dataset_dir / "base-normalization.json")
            (dataset_dir / "episodes" / episode_id).mkdir(parents=True, exist_ok=True)
            if name == "correction":
                for path, pixels in pending_assets.items():
                    imageio.imwrite(dataset_dir / "episodes" / episode_id / path.name, pixels)
            manifest = dict(base_manifest)
            manifest.update({
                "records_path": str(final_root / name / "records.jsonl"),
                "episodes": list(base_manifest.get("episodes", [])) + [layout_episode],
                "counts": _count_roles(rows), "record_count": len(rows),
                "episode_count": len(base_manifest.get("episodes", [])) + 1,
                "success_count": sum(bool(item.get("success")) for item in
                                      list(base_manifest.get("episodes", [])) + [layout_episode]),
                "correction_record_count": len(pending_records) if name == "correction" else 0,
                "demonstration_control_count": len(pending_records) if name == "demonstration" else 0,
                "shared_original_train_anchor_count": len(anchors),
                "correction_replay": {
                    "kind": "qualified_privileged_correction_distillation_comparison",
                    "qualification_report": str(qualification_report_path),
                    "teacher_state_access": "evaluator_only",
                    "source_fault": fault,
                    "source_initial_proprio_matches": True,
                    "replayed_prefix_steps": len(prefix),
                    "teacher_action_count": len(teacher_actions),
                    "teacher_chunk_count": len(pending_records),
                    "terminal_verification_steps": verification["steps"],
                    "final_step_matches_qualification": True,
                    "shared_anchor_seed": seed,
                    "source_hashes": source_hashes,
                    "qualification_gates": gates,
                    "data_scope": "train workers only; dev/test and non-worker rows preserved",
                    "limits": ["Teacher is privileged and may differ from historical baseline oracle",
                               "Bounded repair/distillation comparison; not pure causal collection or efficacy evidence",
                               "No policy, intervention, or terminal-verification actions are worker targets"],
                },
                "train_eligible": all(gates.values()),
                "teacher_state_access": "evaluator_only",
            })
            (dataset_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        final_root.mkdir(parents=True, exist_ok=True)
        os.replace(staging / "correction", final_paths[0])
        os.replace(staging / "demonstration", final_paths[1])
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return {"kind": "cup_privileged_correction_record_comparison",
            "correction_records_path": str(final_paths[0] / "records.jsonl"),
            "demonstration_records_path": str(final_paths[1] / "records.jsonl"),
            "teacher_chunks": len(pending_records),
            "shared_anchor_rows": len(anchors),
            "teacher_actions": len(teacher_actions),
            "steps": final_steps, "success": True,
            "source_hashes": source_hashes,
            "limits": "Bounded repair/distillation comparison; not pure causal-state collection or efficacy evidence"}


__all__ = ["build_correction_records"]
