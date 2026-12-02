"""Collect successful expert control and checkpoint labels without actor leakage."""
from __future__ import annotations

import json
from pathlib import Path

from sep.actor_history import ACTOR_HISTORY_VERSION, history_indices
from sep.demonstrations import cup_normalization, expert_chunk_eligible, normalize_controller_action, retained_language_examples


def collect_cup_dataset(checkpoint_path: str, output_dir: str, *, seeds_per_split: int = 2,
                        worker_stride: int = 8, max_steps: int = 500,
                        camera_model: str = "pan_both_v1",
                        history_steps: int = 0) -> dict:
    if not 1 <= seeds_per_split <= 8 or worker_stride < 1 or history_steps not in (0, 8):
        raise ValueError("seeds_per_split must be 1..8, worker_stride positive, and history_steps 0 or 8")
    import numpy as np
    import imageio.v3 as imageio
    import imageio.v2 as video
    from experiments.robot.openvla_utils import resize_image_for_policy
    from experiments.robot.libero.libero_utils import quat2axisangle
    from sep.cup_env import CupToTrayEnv, layout_family_id

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    key = "cup_controller_bounds_v1"
    stats = cup_normalization()
    (output / "base-normalization.json").write_text(
        (Path(checkpoint_path) / "dataset_statistics.json").read_text())
    (output / "normalization.json").write_text(json.dumps({key: stats}, indent=2))
    summaries = []
    counts = {split: {"worker": 0, "supervisor": 0} for split in ["train", "dev", "test"]}
    records_path = output / "records.jsonl"
    with records_path.open("w") as records, (output / "evaluator-episodes.jsonl").open("w") as evaluator:
        for split in ["train", "dev", "test"]:
            for scene_seed in range(seeds_per_split):
                for condition in ["clean", "recoverable_slip", "ambiguous"]:
                    episode_id = f"cup-{split}-seed{scene_seed}-{condition}"
                    episode_dir = output / "episodes" / episode_id
                    episode_dir.mkdir(parents=True)
                    env = CupToTrayEnv(family=split, scene_seed=scene_seed,
                                       condition=condition, resolution=256, camera_model=camera_model)
                    try:
                        result = env.oracle_rollout(max_steps=max_steps)
                    finally:
                        env.close()
                    transitions = result["transitions"]
                    control_start = next((i for i, row in enumerate(transitions)
                                          if row["phase"] != "initial_settle"), len(transitions))
                    if result["success"] and condition == "recoverable_slip" and not any(
                            row.get("action_source") == "intervention" for row in transitions):
                        raise ValueError("Slip episode succeeded without a logged physical fault injection")
                    summary = {k: v for k, v in result.items() if k not in {"frames", "transitions"}}
                    summary.update(episode_id=episode_id, split=split, condition=condition)
                    evaluator.write(json.dumps(summary) + "\n")
                    evaluator.flush()
                    summaries.append(summary)
                    frames = result.get("frames", [])
                    if frames:
                        with video.get_writer(str(episode_dir / "oracle.mp4"), fps=20) as writer:
                            for frame in frames:
                                writer.append_data(frame)
                    # Image files contain actor-visible pixels only. Pose labels,
                    # episode outcomes and controller phase stay out of prompts.
                    saved_observations = {}
                    def observation_assets(observation_index):
                        if observation_index in saved_observations:
                            return saved_observations[observation_index]
                        observation = transitions[observation_index]["obs"]
                        paths = {}
                        for field, name in [("agentview_image", "image_path"),
                                            ("robot0_eye_in_hand_image", "wrist_image_path")]:
                            if field not in observation:
                                raise ValueError(f"Missing actor camera {field}")
                            filename = episode_dir / f"{observation_index:04d}-{name}.png"
                            pixels = resize_image_for_policy(np.asarray(observation[field])[::-1, ::-1], 224)
                            imageio.imwrite(filename, pixels)
                            paths[name] = str(filename)
                        saved_observations[observation_index] = paths
                        return paths

                    for index, transition in enumerate(transitions):
                        decision = transition.get("checkpoint_decision_evaluator_only")
                        event_type = "blocking_checkpoint" if decision else "progress"
                        if not decision and index % 32 == 0 and transition.get("action_source") == "expert":
                            decision = "WAIT"
                        sequence = transitions[index:index + 8]
                        use_worker = bool(result["success"] and expert_chunk_eligible(
                            transitions, index, control_start, worker_stride))
                        if not decision and not use_worker:
                            continue
                        obs = transition["obs"]
                        paths = observation_assets(index)
                        proprio = np.concatenate([obs["robot0_eef_pos"],
                                                  quat2axisangle(obs["robot0_eef_quat"]),
                                                  obs["robot0_gripper_qpos"]]).tolist()
                        common = {"episode_id": episode_id, "family_id": split,
                                  "split": split, "timestep": index, **paths,
                                  "proprio": proprio,
                                  "image_preprocessing": "libero_180deg_then_upstream_jpeg_lanczos_224",
                                  "instruction": result.get("task_spec", {}).get(
                                      "task_language", "Pick up the red coffee mug and place it on the wooden tray.")}
                        common["family_id"] = layout_family_id(result["task_spec"])
                        if history_steps == 8:
                            past_index, action_indices = history_indices(index, history_steps)
                            past_obs = transitions[past_index]["obs"]
                            past_paths = observation_assets(past_index)
                            past_proprio = np.concatenate([past_obs["robot0_eef_pos"],
                                                           quat2axisangle(past_obs["robot0_eef_quat"]),
                                                           past_obs["robot0_gripper_qpos"]]).tolist()
                            common["actor_history"] = {
                                "version": ACTOR_HISTORY_VERSION,
                                "physical_steps_ago": index - past_index,
                                "image_path": past_paths["image_path"],
                                "wrist_image_path": past_paths["wrist_image_path"],
                                "proprio": past_proprio,
                                "recent_controller_actions": [transitions[j]["action"] for j in action_indices],
                            }
                        if use_worker:
                            actions = [normalize_controller_action(row["action"], stats["action"])
                                       for row in sequence]
                            records.write(json.dumps({**common, "role": "worker",
                                                      "action_source": "expert",
                                                      "controller_actions": [row["action"] for row in sequence],
                                                      "normalized_actions": actions,
                                                      "action_units": "normalized_dataset",
                                                      "normalization_key": key}) + "\n")
                            counts[split]["worker"] += 1
                        if decision:
                            if decision not in {"ACCEPT", "REVISE", "VERIFY", "WAIT"}:
                                raise ValueError(f"Unknown checkpoint decision {decision}")
                            records.write(json.dumps({**common, "role": "supervisor",
                                                      "decision": decision,
                                                      "event_type": event_type}) + "\n")
                            counts[split]["supervisor"] += 1
                    records.flush()
                    print(f"collected {episode_id}: success={result['success']} rows={counts[split]}", flush=True)
        for example in retained_language_examples():
            records.write(json.dumps(example) + "\n")
    report = {"kind": "custom_cup_expert_collection", "records_path": str(records_path),
              "camera_model": camera_model,
              "counts": counts, "episodes": summaries,
              "success_count": sum(bool(e["success"]) for e in summaries),
              "episode_count": len(summaries),
              "normalization_key": key, "fault_actions_excluded_from_imitation": True,
              "warmup_excluded_from_imitation": True,
              "initial_settle_physical_steps": 30,
              "normalization_source": stats["source"],
              "teacher_state_access": "evaluator_only",
              "image_preprocessing": "rotated, resized 224; trainer applies upstream center crop once"}
    if history_steps == 8:
        report.update(history_steps=8, num_images=4)
    report["train_eligible"] = bool(summaries) and all(
        episode["success"] and (episode["condition"] != "recoverable_slip" or episode["recovered"])
        for episode in summaries)
    report["collection_gate"] = "Every requested oracle episode must complete; every slip must recover"
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
