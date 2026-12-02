"""Bounded physical pilot for worker policies with explicit lift checkpoints.

This is a custom task pilot, not a five-arm architecture comparison or a
general claim about tied or single-context supervisors.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any


class LiftCheckpointTrigger:
    """Detect a lift from actor-visible EEF height after a required descent."""

    def __init__(self, initial_eef_z: float, *, descent_m: float = 0.10,
                 rise_m: float = 0.035) -> None:
        if not all(math.isfinite(float(x)) for x in (initial_eef_z, descent_m, rise_m)):
            raise ValueError("trigger values must be finite")
        if descent_m <= 0 or rise_m <= 0:
            raise ValueError("trigger thresholds must be positive")
        self.initial_eef_z = float(initial_eef_z)
        self.minimum_eef_z = float(initial_eef_z)
        self.descent_m = float(descent_m)
        self.rise_m = float(rise_m)
        self.triggered = False

    def update(self, eef_z: float) -> bool:
        value = float(eef_z)
        if not math.isfinite(value):
            raise ValueError("EEF height must be finite")
        self.minimum_eef_z = min(self.minimum_eef_z, value)
        descended = self.initial_eef_z - self.minimum_eef_z >= self.descent_m
        if not self.triggered and descended and value - self.minimum_eef_z >= self.rise_m:
            self.triggered = True
        return self.triggered


def evaluate_checkpoint_pilot(checkpoint_path: str, training_dir: str, output_dir: str, *,
                              mode: str = "worker_only", condition: str = "clean",
                              family: str = "train", seed: int = 0,
                              max_steps: int = 500, runtime: Any | None = None,
                              camera_model: str = "pan_both_v1", history_steps: int = 0,
                              revision_goal_mode: str = "original_task") -> dict[str, Any]:
    """Run one bounded physical cup episode with a worker and optional checkpoint policy."""
    import numpy as np
    import torch
    import imageio.v2 as video
    from PIL import Image

    from experiments.robot.openvla_utils import resize_image_for_policy
    from experiments.robot.libero.libero_utils import quat2axisangle
    from sep.cup_env import CupToTrayEnv
    from sep.demonstrations import denormalize_controller_action
    from sep.runtime import CheckpointExecutor, Decision, Evidence
    from sep.cup_goals import revised_worker_instruction, recovery_goal_id
    from sep.shared_training import predict_worker, score_supervisor
    if revision_goal_mode not in {"original_task", "regrasp_then_finish_v1"}:
        raise ValueError("unsupported revision_goal_mode")
    if history_steps not in (0, 8):
        raise ValueError("history_steps must be 0 or 8")

    if mode not in {"worker_only", "learned_checkpoint", "oracle_checkpoint", "scripted_visual", "single_context"}:
        raise ValueError("Unknown checkpoint policy mode")
    if condition not in {"clean", "recoverable_slip", "ambiguous"}:
        raise ValueError("condition must be clean, recoverable_slip, or ambiguous")
    if family not in {"train", "dev", "test"}:
        raise ValueError("family must be train, dev, or test")
    if type(seed) is not int or seed < 0 or type(max_steps) is not int or not 31 < max_steps <= 500:
        raise ValueError("seed must be an integer and max_steps must be 32..500")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    runtime_reused = runtime is not None
    if runtime is None:
        from sep.shared_training import load_shared
        runtime = load_shared(checkpoint_path,
            lora_path=str(Path(training_dir) / "shared_adapter") if training_dir else None,
            num_images=4 if history_steps else 2)
    if runtime.num_images != (4 if history_steps else 2):
        raise ValueError("Runtime image count does not match actor history configuration")
    from sep.history_runtime import RobotActorHistory
    history = RobotActorHistory() if history_steps else None
    torch.cuda.reset_peak_memory_stats(runtime.device)
    action_stats = runtime.model.norm_stats[runtime.normalization_key]["action"]
    env = CupToTrayEnv(family, seed, condition, resolution=256, camera_model=camera_model)
    env._rollout_max_steps = max_steps
    episode_dir = root / f"{family}-seed{seed}-{mode}-{condition}"
    episode_dir.mkdir(parents=True, exist_ok=True)
    trace: list[dict[str, Any]] = []
    frames: list[Any] = []
    query_seconds: list[float] = []
    worker_query_seconds: list[float] = []
    supervisor_query_seconds: list[float] = []
    verification_calls = 0
    supervisor_queries = 0
    scripted_verifier_seconds = []
    joint_query_seconds = []
    checkpoint_count = 0
    slip_injected = False
    stopped_reason: str | None = None
    bddl_success = False
    gripper_open = False
    terminal_verification: dict[str, Any] | None = None
    queue: list[Any] = []
    executor = CheckpointExecutor("cup-to-tray-original-goal") if mode != "worker_only" else None
    executor_event_index = 0
    trigger: LiftCheckpointTrigger | None = None
    first_trigger_physical_step: int | None = None
    initial_actor_proprio_sha256: str | None = None
    last_camera_capture_at: datetime | None = None
    fault_held_before: bool | None = None
    fault_held_after: bool | None = None
    fault_valid: bool | None = None
    fault_steps = 0
    control_started = None

    def record_executor_events() -> None:
        nonlocal executor_event_index
        if executor is None:
            return
        for event in executor.events[executor_event_index:]:
            item = {"type": "executor_event", **event.as_dict()}
            trace.append(item)
        executor_event_index = len(executor.events)

    def fresh_actor_observation() -> dict[str, Any]:
        nonlocal last_camera_capture_at
        # Re-read actual simulator cameras after a checkpoint request; occlusion
        # affects only the actor-facing copy returned by _actor_observation.
        env._raw_obs = env._base_env()._get_observations(force_update=True)
        last_camera_capture_at = datetime.now(timezone.utc)
        obs = env._actor_observation()
        if history:
            history.observe(env.steps, obs)
        frames.append(np.asarray(obs["agentview_image"])[::-1, ::-1].copy())
        return obs

    def prepare_images(obs: dict[str, Any]) -> tuple[Any, Any]:
        primary_pixels = np.asarray(obs["agentview_image"])[::-1, ::-1]
        wrist_pixels = np.asarray(obs["robot0_eye_in_hand_image"])[::-1, ::-1]
        primary = Image.fromarray(np.asarray(resize_image_for_policy(primary_pixels, 224))).convert("RGB")
        wrist = Image.fromarray(np.asarray(resize_image_for_policy(wrist_pixels, 224))).convert("RGB")
        return primary, wrist

    def proprio_of(obs: dict[str, Any]) -> list[float]:
        return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                               obs["robot0_gripper_qpos"]]).astype(float).tolist()

    def log_action(obs: dict[str, Any], normalized: list[float], action: list[float],
                   phase: str) -> None:
        trace.append({"type": "action", "step": env.steps, "phase": phase,
                      "normalized_prediction": normalized, "executed_action": action})

    def step_physical(action: list[float], phase: str) -> dict[str, Any]:
        nonlocal bddl_success, gripper_open
        if history:
            history.action(env.steps, action)
        obs, _, _, _ = env.step(action)
        if history:
            history.observe(env.steps, obs)
        frames.append(np.asarray(obs["agentview_image"])[::-1, ::-1].copy())
        bddl_success = bool(env._base_env()._check_success())
        qpos = np.asarray(obs["robot0_gripper_qpos"])
        gripper_open = bool(qpos[0] > .03 and qpos[1] < -.03)
        trace.append({"type": "physical_transition", "step": env.steps, "phase": phase,
                      "executed_action": [float(x) for x in action],
                      "bddl_success": bddl_success, "gripper_open": gripper_open,
                      "actor_proprio_for_replay": {
                          key: np.asarray(obs[key]).astype(float).tolist() for key in
                          ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")},
                      "mug_position_evaluator_only": env._position("red_coffee_mug_1")})
        return obs

    try:
        obs = env.reset(seed=seed, condition=condition)
        if history:
            history.observe(env.steps, obs)
        control_started = time.monotonic()
        # External physical settling is identical across modes and counts toward
        # the physical step cap. Establish the evaluator-only cup floor baseline
        # and actor-visible trigger baseline only after settling has completed.
        for i in range(30):
            if env.steps >= max_steps:
                stopped_reason = "step_cap_during_reset_settling"
                break
            obs = step_physical([0., 0., 0., 0., 0., 0., -1.], "reset_settling")
        env._initial_cup_z = float(env._position("red_coffee_mug_1")[2])
        initial_eef_z = float(obs["robot0_eef_pos"][2])
        initial_actor_proprio_sha256 = hashlib.sha256(
            json.dumps(proprio_of(obs), separators=(",", ":")).encode("utf-8")).hexdigest()
        trigger = LiftCheckpointTrigger(initial_eef_z)
        frames.append(np.asarray(obs["agentview_image"])[::-1, ::-1].copy())
        original_task_language = env.spec["task_language"]
        task_language = original_task_language
        goal_instruction_updates = 0

        with torch.inference_mode():
            while stopped_reason is None and env.steps < max_steps and not (bddl_success and gripper_open):
                if not queue:
                    obs = fresh_actor_observation()
                    image, wrist = prepare_images(obs)
                    prop = proprio_of(obs)
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    chunk = predict_worker(runtime, image, prop, task_language, wrist,
                        actor_history=history.inputs(env.steps) if history else None).numpy()
                    torch.cuda.synchronize()
                    latency = time.monotonic() - started
                    query_seconds.append(latency)
                    worker_query_seconds.append(latency)
                    if chunk.shape != (8, 7) or not np.isfinite(chunk).all():
                        raise ValueError("Invalid learned worker output")
                    queue = list(chunk)
                    trace.append({"type": "worker_query", "step": env.steps,
                                  "query_index": len(query_seconds),
                                  "occluded": bool(env._occlusion_active),
                                  "task_language": task_language,
                                  "ultimate_task_language": original_task_language,
                                  "goal_id": executor.goal_id if executor else "cup-to-tray-original-goal",
                                  "subgoal_revision": executor.revision if executor else 0})
                    # In the worker-only ambiguous condition, consume the one
                    # masked query and then restore cameras for subsequent input.
                    if env._occlusion_active and condition == "ambiguous" and checkpoint_count == 1:
                        env._occlusion_active = False
                        obs = fresh_actor_observation()
                        trace.append({"type": "camera_unmasked", "step": env.steps,
                                      "reason": "worker_query_generated_from_masked_checkpoint_view"})

                normalized = np.asarray(queue.pop(0), dtype=float)
                controller_action = denormalize_controller_action(np.clip(normalized, -1., 1.), action_stats)
                action = np.clip(controller_action, -1., 1.).tolist()
                action[-1] = 1. if action[-1] > 0 else -1.
                log_action(obs, normalized.tolist(), action, "worker")
                obs = step_physical(action, "worker")

                if trigger is not None and trigger.update(float(obs["robot0_eef_pos"][2])):
                    checkpoint_count += 1
                    if first_trigger_physical_step is None:
                        first_trigger_physical_step = env.steps
                    trigger_minimum = trigger.minimum_eef_z
                    trigger_descent = trigger.descent_m
                    trigger_rise = trigger.rise_m
                    trigger = None
                    queue = []
                    trace.append({"type": "lift_checkpoint_trigger", "step": env.steps,
                                  "checkpoint_number": checkpoint_count,
                                  "eef_z": float(obs["robot0_eef_pos"][2]),
                                  "minimum_eef_z": trigger_minimum,
                                  "descent_threshold_m": trigger_descent,
                                  "rise_threshold_m": trigger_rise,
                                  "held_evaluator_only": bool(env._is_held())})
                    checkpoint_id = f"lift-{checkpoint_count}"
                    revision = executor.revision if executor is not None else 0
                    if executor is not None:
                        executor.request_checkpoint(checkpoint_id, blocking=True)
                        record_executor_events()

                    # The ambiguity condition masks exactly the first checkpoint
                    # query. Slip actions are real environment steps while the
                    # supervisor is gated, and count against the cap.
                    if condition == "ambiguous" and checkpoint_count == 1:
                        env._occlusion_active = True
                    if condition == "recoverable_slip" and checkpoint_count == 1 and not slip_injected:
                        slip_injected = True
                        fault_held_before = bool(env._is_held())
                        for j in range(14):
                            if env.steps >= max_steps:
                                stopped_reason = "step_cap_during_slip_injection"
                                break
                            phase = "recoverable_slip_open" if j < 6 else "recoverable_slip_settle"
                            obs = step_physical([0., 0., 0., 0., 0., 0., -1.], phase)
                            fault_steps += 1
                        fault_held_after = bool(env._is_held())
                        fault_valid = bool(fault_held_before and not fault_held_after)
                        trace.append({"type": "physical_fault_injection", "step": env.steps,
                                      "actions": fault_steps, "open_actions": min(fault_steps, 6),
                                      "settle_actions": max(0, fault_steps - 6),
                                      "teleport": False, "evaluator_only": True,
                                      "held_before": fault_held_before,
                                      "held_after": fault_held_after,
                                      "fault_valid": fault_valid})
                        if checkpoint_count < 3:
                            trigger = LiftCheckpointTrigger(float(obs["robot0_eef_pos"][2]),
                                                            descent_m=.02, rise_m=.035)
                            trace.append({"type": "lift_trigger_rearmed", "step": env.steps,
                                          "checkpoint_number": checkpoint_count + 1,
                                          "descent_threshold_m": .02, "rise_threshold_m": .035,
                                          "reason": "post_fault_regrasp_replanning"})
                    if stopped_reason is not None:
                        break

                    obs = fresh_actor_observation()
                    queue = []
                    if mode == "worker_only":
                        trace.append({"type": "worker_replan", "step": env.steps,
                                      "checkpoint_number": checkpoint_count,
                                      "verifier_invoked": False,
                                      "occluded": bool(env._occlusion_active)})
                        # Next loop issues a fresh policy query; for ambiguity it
                        # is generated from the masked frame then unmasked above.
                        continue

                    admitted = False
                    while not admitted and stopped_reason is None:
                        if verification_calls >= 3:
                            stopped_reason = "verification_call_limit_without_admission"
                            break
                        decision_observation_occluded = bool(env._occlusion_active)
                        if mode == "learned_checkpoint":
                            image, wrist = prepare_images(obs)
                            prop = proprio_of(obs)
                            torch.cuda.synchronize()
                            started = time.monotonic()
                            scores = score_supervisor(runtime, image, prop, task_language,
                                                      "blocking_checkpoint", wrist,
                                                      actor_history=history.inputs(env.steps) if history else None)
                            torch.cuda.synchronize()
                            latency = time.monotonic() - started
                            query_seconds.append(latency)
                            supervisor_query_seconds.append(latency)
                            supervisor_queries += 1
                            decision = Decision(max(scores, key=scores.get))
                            evaluator_held_for_audit = bool(env._is_held())
                        elif mode == "single_context":
                            from sep.unified_policy import predict_unified
                            image, wrist = prepare_images(obs)
                            torch.cuda.synchronize()
                            started = time.monotonic()
                            joint_chunk, scores = predict_unified(runtime, image, proprio_of(obs), task_language,
                                wrist, actor_history=history.inputs(env.steps) if history else None,
                                event_type="blocking_checkpoint")
                            torch.cuda.synchronize()
                            latency = time.monotonic() - started
                            joint_query_seconds.append(latency)
                            query_seconds.append(latency)
                            supervisor_queries += 1
                            if tuple(joint_chunk.shape) != (8, 7) or not torch.isfinite(joint_chunk).all():
                                raise ValueError("Invalid joint-context motor chunk")
                            decision = Decision(max(scores, key=scores.get))
                            evaluator_held_for_audit = bool(env._is_held())
                            trace.append({"type": "joint_checkpoint_query", "step": env.steps,
                                "decision": decision.value, "subgoal_revision": revision,
                                "motor_chunk_retained": decision == Decision.ACCEPT,
                                "normalized_candidate": joint_chunk.tolist(),
                                "transformer_forward_calls": 1})
                        elif mode == "scripted_visual":
                            from sep.visual_verifier import scripted_wrist_decision
                            started = time.monotonic()
                            visual_result = scripted_wrist_decision(Image.fromarray(
                                np.asarray(obs["robot0_eye_in_hand_image"])[::-1, ::-1]))
                            scripted_verifier_seconds.append(time.monotonic() - started)
                            decision = Decision(visual_result["decision"])
                            evaluator_held_for_audit = bool(env._is_held())
                        else:
                            # Oracle may inspect simulator held-state only here;
                            # its actor observation and checkpoint timing match.
                            if env._occlusion_active:
                                decision = Decision.VERIFY
                            else:
                                decision = Decision.ACCEPT if env._is_held() else Decision.REVISE
                            evaluator_held_for_audit = bool(env._is_held())
                        verification_calls += 1

                        evidence_time = last_camera_capture_at
                        if evidence_time is None:
                            stopped_reason = "missing_fresh_camera_capture_timestamp"
                            break
                        decision_time = datetime.now(timezone.utc)
                        if executor is None:
                            raise RuntimeError("checkpoint mode requires an executor")
                        if decision == Decision.ACCEPT:
                            evidence = [Evidence(f"fresh-{checkpoint_id}", evidence_time,
                                                 "force-updated camera/proprio captured after checkpoint request")]
                            executor.decide(decision, checkpoint_id=checkpoint_id,
                                            revision=revision, evidence=evidence)
                            admitted = executor.worker_may_run
                        elif decision == Decision.REVISE:
                            named_goal = (recovery_goal_id("cup-to-tray-original-goal", executor.revision + 1)
                                          if revision_goal_mode == "regrasp_then_finish_v1" else None)
                            event = executor.decide(decision, checkpoint_id=checkpoint_id, revision=revision,
                                            revised_goal_id=named_goal,
                                            note="clear action chunk; preserve ultimate placement goal")
                            record_executor_events()
                            if event.outcome == "applied" and revision_goal_mode != "original_task":
                                prior_instruction = task_language
                                task_language = revised_worker_instruction(original_task_language, revision_goal_mode)
                                goal_instruction_updates += 1
                                trace.append({"type": "goal_instruction_update", "step": env.steps,
                                    "source_decision": "REVISE", "revision_goal_mode": revision_goal_mode,
                                    "goal_id": executor.goal_id, "subgoal_revision": executor.revision,
                                    "prior_task_language": prior_instruction, "task_language": task_language,
                                    "ultimate_task_language": original_task_language,
                                    "authority": "goal_only"})
                            admitted = executor.worker_may_run
                            queue = []
                            if checkpoint_count < 3:
                                eef_z = float(obs["robot0_eef_pos"][2])
                                trigger = LiftCheckpointTrigger(eef_z, descent_m=.02, rise_m=.035)
                                trace.append({"type": "lift_trigger_rearmed", "step": env.steps,
                                              "checkpoint_number": checkpoint_count + 1,
                                              "descent_threshold_m": .02, "rise_threshold_m": .035})
                        elif decision == Decision.WAIT:
                            executor.decide(decision, checkpoint_id=checkpoint_id, revision=revision,
                                            note="WAIT keeps the worker blocked")
                            stopped_reason = "supervisor_wait_kept_checkpoint_blocked"
                        else:
                            executor.decide(Decision.VERIFY, checkpoint_id=checkpoint_id,
                                            revision=revision, note="fresh evidence requested")
                            if verification_calls >= 3:
                                stopped_reason = "verification_call_limit_without_admission"
                            else:
                                env._occlusion_active = False
                                obs = fresh_actor_observation()
                                trace.append({"type": "verification_observation", "step": env.steps,
                                              "checkpoint_number": checkpoint_count,
                                              "occluded": False,
                                              "oracle_uses_held_predicate": mode == "oracle_checkpoint"})
                        record_executor_events()
                        trace.append({"type": "checkpoint_decision", "step": env.steps,
                                      "checkpoint_id": checkpoint_id, "decision": decision.value,
                                      "mode": mode, "supervisor_scores": scores if mode in {"learned_checkpoint", "single_context"} else None,
                                      "visual_diagnostics": visual_result if mode == "scripted_visual" else None,
                                      "evaluator_held_state_for_audit": evaluator_held_for_audit,
                                      "camera_occluded_at_decision": decision_observation_occluded,
                                      "evaluator_only_label": True,
                                      "camera_capture_timestamp": evidence_time.isoformat(),
                                      "decision_timestamp": decision_time.isoformat(),
                                      "executor_state": executor.state.value})
                        if decision == Decision.VERIFY and mode == "oracle_checkpoint" and stopped_reason is None:
                            # The next common loop call sees the fresh unmasked
                            # image and applies the oracle held predicate then.
                            obs = fresh_actor_observation()
                        admitted = executor.worker_may_run
                    env._occlusion_active = False
                    if mode == "single_context" and admitted and decision == Decision.ACCEPT:
                        queue = list(joint_chunk.numpy())
                        trace.append({"type": "worker_query", "step": env.steps,
                            "query_index": len(query_seconds), "occluded": False,
                            "task_language": task_language, "from_joint_checkpoint_forward": True,
                            "ultimate_task_language": original_task_language, "goal_id": executor.goal_id,
                            "subgoal_revision": revision, "executor_state": executor.state.value})
                    else:
                        # REVISE discards the pre-revision candidate and requests
                        # a fresh worker query under the new executor revision.
                        queue = []
                    if stopped_reason is not None:
                        break

            if bddl_success and gripper_open:
                from sep.terminal_verification import verify_terminal_placement
                terminal_verification = verify_terminal_placement(env, obs, frames, max_steps)
                trace.extend({"type": "terminal_verification", **item}
                             for item in terminal_verification["trace"])
                obs = terminal_verification["obs"]
                bddl_success = bool(terminal_verification["trace"] and
                                    terminal_verification["trace"][-1]["bddl_success"])
                gripper_open = bool(terminal_verification["trace"] and
                                    terminal_verification["trace"][-1]["gripper_open"])
                stopped_reason = ("success" if terminal_verification["success"]
                                  else terminal_verification["reason"])
            elif stopped_reason is None and env.steps >= max_steps:
                stopped_reason = "physical_step_cap"

        control_wall_seconds = time.monotonic() - control_started
        if frames:
            with video.get_writer(str(episode_dir / "rollout.mp4"), fps=20) as writer:
                for frame in frames:
                    writer.append_data(frame)
        (episode_dir / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trace))
        success = bool(bddl_success and gripper_open and terminal_verification is not None
                       and terminal_verification["success"])
        if success and executor is not None and executor.worker_may_run:
            executor.complete(evidence=[Evidence("stable-terminal-placement",
                datetime.now(timezone.utc), "terminal physical settling verification passed")])
            record_executor_events()
            (episode_dir / "trace.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in trace))
        active_probe = (runtime.unified_probe if mode == "single_context" else
                        runtime.supervisor_probe if mode == "learned_checkpoint" else None)
        decisions = [row for row in trace if row.get("type") == "checkpoint_decision"]
        labeled = [{"decision": row["decision"], "expected": "VERIFY" if row["camera_occluded_at_decision"]
                    else "ACCEPT" if row["evaluator_held_state_for_audit"] else "REVISE"} for row in decisions]
        report = {"kind": "custom_cup_checkpoint_development_pilot", "mode": mode,
                  "camera_model": camera_model,
                  "actor_history_steps": history_steps,
                  "num_images": runtime.num_images,
                  "condition": condition, "family": family, "seed": seed,
                  "status": "success" if success else "stopped",
                  "success": success, "bddl_success": bddl_success,
                  "gripper_open": gripper_open, "physical_steps": env.steps,
                  "reset_settling_steps": min(env.steps, 30),
                  "checkpoint_count": checkpoint_count,
                  "supervisor_queries": supervisor_queries,
                  "verification_calls": verification_calls,
                  "worker_queries": sum(row["type"] == "worker_query" for row in trace),
                  "query_seconds": query_seconds, "normalization_key": runtime.normalization_key,
                  "worker_query_seconds": worker_query_seconds,
                  "supervisor_query_seconds": supervisor_query_seconds,
                  "scripted_verifier_seconds": scripted_verifier_seconds,
                  "joint_query_seconds": joint_query_seconds,
                  "checkpoint_classification": {
                      "examples": len(labeled),
                      "correct": sum(row["decision"] == row["expected"] for row in labeled),
                      "false_acceptances_unheld": sum(row["decision"] == "ACCEPT" and row["expected"] == "REVISE" for row in labeled),
                      "unnecessary_interruptions_held": sum(row["decision"] != "ACCEPT" and row["expected"] == "ACCEPT" for row in labeled),
                      "masked_acceptances": sum(row["decision"] == "ACCEPT" and row["expected"] == "VERIFY" for row in labeled),
                      "evaluator_only": True, "rows": labeled},
                  "injected_physical_steps": fault_steps,
                  "control_wall_seconds": control_wall_seconds,
                  "simulation_clock": "synchronous; physical progression pauses during model inference",
                  "fault_valid": fault_valid,
                  "condition_valid": bool(fault_valid) if condition == "recoverable_slip" else True,
                  "recovery_success": bool(success and fault_valid) if condition == "recoverable_slip" else None,
                  "stop_reason": stopped_reason,
                  "terminal_verification": ({"success": terminal_verification["success"],
                      "steps": terminal_verification["steps"],
                      "reason": terminal_verification["reason"]}
                      if terminal_verification is not None else None),
                  "training_dir": training_dir or None,
                  "revision_goal_mode": revision_goal_mode,
                  "ultimate_task_language": original_task_language,
                  "final_worker_task_language": task_language,
                  "goal_instruction_updates": goal_instruction_updates,
                  "supervisor_decoder": ("joint_worker_context_probe" if mode == "single_context" else
                      "scripted_wrist_edges_v1" if mode == "scripted_visual" else
                      "evaluator_oracle" if mode == "oracle_checkpoint" else
                      "none" if mode == "worker_only" else
                      "frozen_linear_probe" if runtime.supervisor_probe is not None else "prefix_token_logits"),
                  "checkpoint_path": checkpoint_path,
                  "same_runtime_for_worker_and_supervisor": mode in {"learned_checkpoint", "single_context"},
                  "context_execution": "one joint forward" if mode == "single_context" else "separate role forwards",
                  "history_implementation": "explicit eight-step window; no persistent KV" if history else "current observations only",
                  "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(runtime.device)),
                  "actor_history_image_bytes": history.image_memory_bytes() if history else 0,
                  "parameter_counts": {
                      "shared_core": sum(p.numel() for p in runtime.model.parameters()),
                      "action_head": sum(p.numel() for p in runtime.action_head.parameters()),
                      "proprio_projector": sum(p.numel() for p in runtime.proprio_projector.parameters()),
                      "active_decision_head": (active_probe["weight"].numel() + active_probe["bias"].numel())
                                              if active_probe else 0},
                  "runtime_reused_across_episodes": runtime_reused,
                  "memory_architecture_comparison": False,
                  "initial_actor_proprio_sha256": initial_actor_proprio_sha256,
                  "first_trigger_physical_step": first_trigger_physical_step,
                  "fault_evaluator_labels": ({"held_before": fault_held_before,
                      "held_after": fault_held_after, "fault_valid": fault_valid}
                      if slip_injected else None),
                  "episode_artifact_path": str(episode_dir),
                  "video_path": str(episode_dir / "rollout.mp4"),
                  "trace_path": str(episode_dir / "trace.jsonl"),
                  "executor_events": [row for row in trace if row["type"] == "executor_event"],
                  "scientific_limits": [
                      "Single-episode bounded development pilot; no efficacy or held-out claim",
                      "Custom checkpoint trigger and synthetic slip/occlusion conditions",
                      "No tied/single-context architecture claim or five-arm comparison",
                      "Only oracle_checkpoint reads evaluator held-state; learned and worker-only receive actor pixels, proprio, and task text",
                  ]}
        (episode_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        env.close()


__all__ = ["LiftCheckpointTrigger", "evaluate_checkpoint_pilot"]
