"""Extract actor-only supervisor labels from saved worker-only physical pilots.

Replays saved actions in the simulator to recover current held-state labels;
it never turns policy actions into worker imitation targets.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Iterable


def select_pilot_episodes(report: dict[str, Any], modes: Iterable[str] = ("worker_only",)
                          ) -> list[dict[str, Any]]:
    requested = set(modes)
    supported = {"worker_only", "learned_checkpoint", "oracle_checkpoint"}
    if not requested or not requested <= supported:
        raise ValueError("modes must select at least one supported pilot mode")
    selected = []
    for episode in report.get("episodes", []):
        if episode.get("mode") != "worker_only" or episode.get("mode") not in requested:
            continue
        family = episode.get("family")
        if family not in {"train", "dev", "test"}:
            raise ValueError(f"worker-only episode has invalid split family: {family!r}")
        selected.append(episode)
    return selected


def select_capture_events(trace: list[dict[str, Any]], *, reset_settling_steps: int = 30
                          ) -> list[tuple[int, dict[str, Any]]]:
    """Keep worker replans and explicitly masked worker queries after settling."""
    result = []
    for index, event in enumerate(trace):
        kind = event.get("type")
        if kind not in {"worker_replan", "worker_query"}:
            continue
        if kind == "worker_query" and event.get("occluded") is not True:
            continue
        step = event.get("step")
        if type(step) is not int or step <= reset_settling_steps:
            continue
        result.append((index, event))
    return result


def physical_actions(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return simulator actions in trace order, including terminal settling."""
    return [event for event in trace
            if event.get("type") == "physical_transition" or
            (event.get("type") == "terminal_verification" and
             isinstance(event.get("executed_action"), list))]


def declared_history_steps(report: dict[str, Any], manifest: dict[str, Any]) -> int:
    """Resolve the optional eight-step history contract and reject mismatches."""
    def declared(obj: dict[str, Any], *, label: str) -> int:
        # Expert collection manifests historically call this ``history_steps``;
        # replay/evaluation reports use ``actor_history_steps``.
        present = [obj[key] for key in ("actor_history_steps", "history_steps") if key in obj]
        if len(present) > 1 and present[0] != present[1]:
            raise ValueError(f"{label} declares conflicting actor history fields")
        value = present[0] if present else 0
        if type(value) is not int or value not in (0, 8):
            raise ValueError("actor_history_steps must be 0 or 8")
        return value

    report_default = declared(report, label="pilot report")
    values = {declared(ep, label="pilot episode") if
              ("actor_history_steps" in ep or "history_steps" in ep) else report_default
              for ep in report.get("episodes", [])}
    base = declared(manifest, label="base manifest")
    if len(values) > 1:
        raise ValueError("pilot episodes declare inconsistent actor_history_steps")
    source = next(iter(values), 0)
    if source != base:
        raise ValueError(f"pilot/base actor history mismatch: {source} != {base}")
    return source


def _trace_path(pilot_dir: Path, report: dict[str, Any], episode: dict[str, Any],
                index: int) -> Path:
    candidate = episode.get("trace_path")
    if candidate is None:
        paths = report.get("trace_paths")
        if isinstance(paths, dict):
            candidate = paths.get(episode.get("episode_id")) or paths.get(str(index))
        elif isinstance(paths, list) and index < len(paths):
            candidate = paths[index]
    if candidate is None and episode.get("episode_artifact_path"):
        candidate = str(Path(episode["episode_artifact_path"]) / "trace.jsonl")
    if candidate is None:
        raise ValueError(f"pilot episode {index} has no trace_path")
    path = Path(candidate)
    return path if path.is_absolute() else pilot_dir / path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"trace row at {path}:{line_no} must be an object")
            rows.append(row)
    return rows


def _layout_family_id(task_spec: dict[str, Any]) -> str:
    from sep.cup_env import layout_family_id
    return layout_family_id(task_spec)


def _resolve_original_state(episode: dict[str, Any], trace: list[dict[str, Any]]) -> tuple[bool | None, bool | None]:
    bddl = episode.get("bddl_success")
    opened = episode.get("gripper_open")
    if type(bddl) is bool and type(opened) is bool:
        return bddl, opened
    for event in reversed(trace):
        if event.get("type") == "terminal_verification":
            return event.get("bddl_success"), event.get("gripper_open")
        if event.get("type") == "physical_transition":
            return event.get("bddl_success"), event.get("gripper_open")
    return None, None


def replay_supervisor_examples(pilot_dir: str, base_records_path: str, output_dir: str,
                               modes: Iterable[str] = ("worker_only",)) -> dict[str, Any]:
    """Replay worker-only traces and append fresh supervisor examples.

    Base rows remain byte-for-byte intact. Replay samples inherit their pilot
    family's split and receive no action targets.
    """
    import numpy as np
    import imageio.v3 as imageio
    from experiments.robot.openvla_utils import resize_image_for_policy
    from experiments.robot.libero.libero_utils import quat2axisangle
    from sep.cup_env import CupToTrayEnv, task_spec as make_task_spec

    pilot_root = Path(pilot_dir)
    pilot_report_path = pilot_root / "report.json"
    pilot_report = json.loads(pilot_report_path.read_text(encoding="utf-8"))
    requested_modes = tuple(modes)
    selected_ids = {id(ep) for ep in select_pilot_episodes(pilot_report, requested_modes)}
    if not selected_ids:
        raise ValueError("pilot report contains no selected worker_only episodes")

    base_path = Path(base_records_path)
    base_lines = base_path.read_text(encoding="utf-8").splitlines(keepends=True)
    base_role_counts = {split: {role: 0 for role in
                        ("supervisor", "worker", "language_retention")}
                        for split in ("train", "dev", "test")}
    base_record_count = 0
    for line in base_lines:
        if not line.strip():
            continue
        base_row = json.loads(line)
        if base_row.get("split") in base_role_counts and base_row.get("role") in base_role_counts[base_row["split"]]:
            base_role_counts[base_row["split"]][base_row["role"]] += 1
        base_record_count += 1
    base_manifest_path = base_path.parent / "manifest.json"
    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    history_steps = declared_history_steps(pilot_report, base_manifest)
    if history_steps:
        from sep.history_runtime import RobotActorHistory
    output_root = Path(output_dir)
    if output_root.resolve() == base_path.parent.resolve():
        raise ValueError("output_dir must differ from the base collection directory")
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_path.parent / "normalization.json", output_root / "normalization.json")
    base_norm = base_path.parent / "base-normalization.json"
    if base_norm.is_file():
        shutil.copy2(base_norm, output_root / "base-normalization.json")

    output_rows: list[dict[str, Any]] = []
    episode_reports = []
    for episode_index, episode in enumerate(pilot_report.get("episodes", [])):
        if id(episode) not in selected_ids:
            continue
        mode = episode["mode"]
        family = episode["family"]
        split = family
        seed = int(episode["seed"])
        condition = episode.get("condition", "clean")
        camera_model = episode.get("camera_model", pilot_report.get("camera_model", "pan_both_v1"))
        trace_file = _trace_path(pilot_root, pilot_report, episode, episode_index)
        trace = _read_jsonl(trace_file)
        actions = physical_actions(trace)
        if not actions:
            raise ValueError(f"worker-only episode has no physical action trace: {trace_file}")
        if len(actions) > 500:
            raise ValueError(f"physical trace exceeds the 500-step replay cap: {trace_file}")
        capture_events = select_capture_events(trace, reset_settling_steps=30)
        env = CupToTrayEnv(family, seed, condition, resolution=256, camera_model=camera_model)
        replay_episode_id = (f"cup-replay-{pilot_root.name}-{mode}-{condition}-"
                             f"{family}-seed{seed}-pilot{episode_index}")
        task = make_task_spec(family, seed, condition, camera_model=camera_model)
        family_id = _layout_family_id(task)
        episode_out = output_root / "replay_episodes" / replay_episode_id
        episode_out.mkdir(parents=True, exist_ok=True)
        capture_indices = {index: event for index, event in capture_events}
        capture_order = 0
        per_step_capture_index: dict[int, int] = {}
        reset_settling_seen = 0
        deduplicated: set[str] = set()
        duplicate_count = 0
        initial_hash_match = False
        history = RobotActorHistory() if history_steps else None
        obs = None
        try:
            obs = env.reset(seed=seed, condition=condition)
            if history:
                history.observe(env.steps, obs)
            env._rollout_max_steps = 500
            for trace_index, event in enumerate(trace):
                if event.get("type") == "physical_transition":
                    action = event.get("executed_action")
                    if not isinstance(action, list) or len(action) != 7:
                        raise ValueError("physical_transition requires a 7D executed_action")
                    if event.get("step") != env.steps + 1:
                        raise ValueError(f"nonsequential physical trace step: expected {env.steps + 1}, got {event.get('step')}")
                    if env.steps < 30:
                        if event.get("phase") != "reset_settling":
                            raise ValueError("first 30 physical replay actions must be reset settling")
                        reset_settling_seen += 1
                    if history:
                        history.action(env.steps, action)
                    obs, _, _, _ = env.step(action)
                    if history:
                        history.observe(env.steps, obs)
                    if env.steps == 30:
                        if reset_settling_seen != 30:
                            raise ValueError("pilot trace does not contain 30 reset settling actions")
                        env._initial_cup_z = float(env._position("red_coffee_mug_1")[2])
                        initial_proprio = np.concatenate([obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(float).tolist()
                        initial_hash = hashlib.sha256(json.dumps(
                            initial_proprio, separators=(",", ":")).encode("utf-8")).hexdigest()
                        initial_hash_match = initial_hash == episode.get("initial_actor_proprio_sha256")
                elif (event.get("type") == "terminal_verification" and
                      isinstance(event.get("executed_action"), list)):
                    if obs is None:
                        raise ValueError("terminal verification precedes reset")
                    if history:
                        history.action(env.steps, event["executed_action"])
                    obs, _, _, _ = env.step(event["executed_action"])
                    if history:
                        history.observe(env.steps, obs)

                if event.get("type") == "camera_unmasked" and history:
                    env._occlusion_active = False
                    env._raw_obs = env._base_env()._get_observations(force_update=True)
                    history.observe(env.steps, env._actor_observation())

                capture_event = capture_indices.get(trace_index)
                if capture_event is None:
                    continue
                if env.steps <= 30:
                    continue
                if capture_event["step"] != env.steps:
                    raise ValueError("Capture timestamp does not match replay physical state")
                occluded = bool(capture_event.get("occluded", False))
                previous_occlusion = env._occlusion_active
                env._occlusion_active = occluded
                env._raw_obs = env._base_env()._get_observations(force_update=True)
                actor_obs = env._actor_observation()
                env._occlusion_active = previous_occlusion
                actor_history = None
                if history:
                    history.observe(env.steps, actor_obs)
                    actor_history = history.inputs(env.steps)
                decision = "VERIFY" if occluded else ("ACCEPT" if env._is_held() else "REVISE")
                primary = resize_image_for_policy(
                    np.asarray(actor_obs["agentview_image"])[::-1, ::-1], 224)
                wrist = resize_image_for_policy(
                    np.asarray(actor_obs["robot0_eye_in_hand_image"])[::-1, ::-1], 224)
                proprio = np.concatenate([actor_obs["robot0_eef_pos"],
                                          quat2axisangle(actor_obs["robot0_eef_quat"]),
                                          actor_obs["robot0_gripper_qpos"]]).astype(float).tolist()
                signature = hashlib.sha256(json.dumps({
                    "primary": hashlib.sha256(np.asarray(primary).tobytes()).hexdigest(),
                    "wrist": hashlib.sha256(np.asarray(wrist).tobytes()).hexdigest(),
                    "proprio": proprio, "decision": decision,
                    "event_type": "blocking_checkpoint"}, sort_keys=True).encode()).hexdigest()
                if actor_history:
                    history_meta = {k: v for k, v in actor_history.items() if k != "_images"}
                    signature = hashlib.sha256(signature.encode() + json.dumps(
                        history_meta, sort_keys=True).encode() + b"".join(
                            image.tobytes() for image in actor_history["_images"])).hexdigest()
                if signature in deduplicated:
                    duplicate_count += 1
                    continue
                deduplicated.add(signature)
                event_step = int(capture_event["step"])
                ordinal = per_step_capture_index.get(event_step, 0)
                per_step_capture_index[event_step] = ordinal + 1
                timestep = event_step * 1000 + ordinal
                primary_path = episode_out / f"{timestep:08d}-image.png"
                wrist_path = episode_out / f"{timestep:08d}-wrist.png"
                imageio.imwrite(primary_path, primary)
                imageio.imwrite(wrist_path, wrist)
                row = {"episode_id": replay_episode_id, "family_id": family_id,
                    "split": split, "timestep": timestep, "physical_step": event_step,
                    "role": "supervisor", "image_path": str(primary_path),
                    "wrist_image_path": str(wrist_path), "proprio": proprio,
                    "instruction": task["task_language"],
                    "image_preprocessing": "libero_180deg_then_upstream_jpeg_lanczos_224",
                    "decision": decision, "event_type": "blocking_checkpoint",
                    "source": "on_policy_worker_only_physical_replay",
                    "capture_source": capture_event["type"], "camera_occluded": occluded}
                if actor_history:
                    for image_i, image in enumerate(actor_history.pop("_images")):
                        past_path = episode_out / f"{timestep:08d}-history-{image_i}.png"
                        image.save(past_path)
                        actor_history["image_path" if image_i == 0 else "wrist_image_path"] = str(past_path)
                    row["actor_history"] = actor_history
                output_rows.append(row)
                capture_order += 1
            final_bddl = bool(env._base_env()._check_success())
            final_qpos = np.asarray(obs["robot0_gripper_qpos"])
            final_open = bool(final_qpos[0] > .03 and final_qpos[1] < -.03)
            original_bddl, original_open = _resolve_original_state(episode, trace)
            bddl_agreement = (final_bddl == original_bddl) if type(original_bddl) is bool else False
            open_agreement = (final_open == original_open) if type(original_open) is bool else False
            equivalent = bool(initial_hash_match and bddl_agreement and open_agreement)
            episode_reports.append({"episode_id": replay_episode_id, "mode": mode,
                "camera_model": camera_model,
                "actor_history_steps": history_steps,
                "num_images": 4 if history_steps else 2,
                "family": family, "split": split, "condition": condition, "seed": seed,
                "trace_path": str(trace_file), "replay_captures": capture_order,
                "deduplicated_captures": duplicate_count,
                "original_final_state": {"bddl_success": original_bddl, "gripper_open": original_open},
                "replayed_final_state": {"bddl_success": final_bddl, "gripper_open": final_open},
                "agreement": {"bddl_success": bddl_agreement, "gripper_open": open_agreement},
                "initial_proprio_hash_matches": initial_hash_match,
                "replay_equivalent": equivalent,
                "replay_equivalence_limit": "Initial proprio hash and final predicates only; not full simulator-state equality"})
        finally:
            env.close()

    merged_path = output_root / "records.jsonl"
    with merged_path.open("w", encoding="utf-8") as stream:
        stream.writelines(base_lines)
        if base_lines and not base_lines[-1].endswith("\n"):
            stream.write("\n")
        for row in output_rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    manifest = dict(base_manifest)
    manifest["records_path"] = str(merged_path)
    manifest["on_policy_supervisor_replay"] = {
        "source": "worker_only_physical_policy_replay",
        "actor_history_steps": history_steps,
        "num_images": 4 if history_steps else 2,
        "pilot_report_path": str(pilot_report_path),
        "pilot_modes_selected": ["worker_only"],
        "added_supervisor_records": len(output_rows),
        "counts_by_split": {split: sum(row["split"] == split for row in output_rows)
                             for split in ("train", "dev", "test")},
        "episodes": episode_reports,
        "policy_actions_used_as_worker_targets": False,
        "ready_for_training": bool(output_rows) and all(e["replay_equivalent"] for e in episode_reports),
        "sample_index_encoding": "timestep = physical_step * 1000 + capture_ordinal",
        "replay_equivalence_required_for_claim": True,
        "limits": ["On-policy supervisor replay examples only; policy behavior is not taught as action targets",
                   "Replay is not labeled equivalent when either final BDDL or gripper-open state differs",
                   "History support replays actor observations/actions only; it does not prove full simulator-state equality",
                   "No final held-out result or five-arm comparison"]}
    manifest["merged_record_counts"] = {split: {
        role: base_role_counts[split][role] +
        sum(row.get("split") == split and row.get("role") == role for row in output_rows)
        for role in ("supervisor", "worker", "language_retention")}
        for split in ("train", "dev", "test")}
    manifest["merged_record_count"] = base_record_count + len(output_rows)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"kind": "cup_on_policy_supervisor_replay", "records_path": str(merged_path),
            "manifest_path": str(output_root / "manifest.json"),
            "actor_history_steps": history_steps,
            "num_images": 4 if history_steps else 2,
            "added_supervisor_records": len(output_rows),
            "base_record_count": base_record_count,
            "merged_record_count": base_record_count + len(output_rows),
            "episodes": episode_reports,
            "policy_actions_used_as_worker_targets": False,
            "interpretation": "On-policy supervisor labels from physical worker-only replay; not a final held-out result or five-arm comparison"}


__all__ = ["select_pilot_episodes", "select_capture_events", "physical_actions", "declared_history_steps",
           "replay_supervisor_examples"]
