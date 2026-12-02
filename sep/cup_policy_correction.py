"""Continue a two-camera learned worker from an existing live environment state."""
from __future__ import annotations

from typing import Any


def continue_policy(env: Any, runtime: Any, max_steps: int = 500) -> dict[str, Any]:
    """Run the loaded actor from its current state, then strictly verify release.

    This performs no reset, warmup, or condition fault. ``max_steps`` is an
    absolute cap, so prior physical actions count against the same 500-step
    budget. Model inputs use only the actor's current images, proprioception,
    and the original task instruction.
    """
    import numpy as np
    import torch
    from PIL import Image
    from experiments.robot.openvla_utils import resize_image_for_policy
    from experiments.robot.libero.libero_utils import quat2axisangle
    from sep.shared_training import predict_worker
    from sep.demonstrations import denormalize_controller_action
    from sep.terminal_verification import verify_terminal_placement

    if type(max_steps) is not int or not 1 <= max_steps <= 500:
        raise ValueError("max_steps must be an integer in [1, 500]")
    if getattr(runtime, "num_images", None) != 2:
        raise ValueError("policy correction requires the qualified two-camera runtime")
    start_step = env.steps
    if type(start_step) is not int or start_step < 0:
        raise ValueError("environment steps must be a non-negative integer")
    step_cap = min(max_steps, getattr(env, "_rollout_max_steps", 500), 500)
    env._rollout_max_steps = step_cap
    transitions: list[dict[str, Any]] = []
    frames: list[Any] = []
    events: list[dict[str, Any]] = []
    verification_result = None
    queue: list[Any] = []
    action_stats = runtime.model.norm_stats[runtime.normalization_key]["action"]
    instruction = env.spec["task_language"]
    queries = 0
    stop_reason = "physical_step_limit"
    obs = env._actor_observation()

    def result(success: bool) -> dict[str, Any]:
        return {"success": bool(success), "steps": env.steps,
                "steps_used": env.steps - start_step, "start_step": start_step,
                "step_cap": step_cap, "transitions": transitions, "frames": frames,
                "events": events, "terminal_verification": verification_result,
                "provenance": {
                    "kind": "learned_policy_physical_correction",
                    "state_source": "caller_live_worker_environment",
                    "action_source": "loaded_two_camera_policy",
                    "model_inputs": ["current external image", "current wrist image",
                                     "current proprioception", "original task instruction"],
                    "evaluator_geometry_used_for_policy_input": False,
                    "reset_warmup_or_condition_fault_replayed": False,
                    "total_rollout_step_cap": 500,
                    "success_predicate": "20-step released_goal_state verification",
                    "training_records_created": False,
                    "claim_limit": "policy correction qualification only; no efficacy or dataset claim",
                    "policy_queries": queries,
                    "stop_reason": stop_reason}}

    if env.steps > step_cap:
        stop_reason = "starting_state_exceeds_step_cap"
        return result(False)

    # Match cup_worker: preserve its released-goal stop rule even if LIBERO's
    # wrapper marks done earlier (for example, mug inside tray but still held).
    while env.steps < step_cap:
        frame = np.asarray(obs["agentview_image"])[::-1, ::-1]
        frames.append(frame.copy())
        if not queue:
            image = Image.fromarray(np.asarray(resize_image_for_policy(frame, 224))).convert("RGB")
            wrist_frame = np.asarray(obs["robot0_eye_in_hand_image"])[::-1, ::-1]
            wrist = Image.fromarray(np.asarray(resize_image_for_policy(wrist_frame, 224))).convert("RGB")
            proprio = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                      obs["robot0_gripper_qpos"]]).astype(float).tolist()
            with torch.inference_mode():
                predicted = predict_worker(runtime, image, proprio, instruction, wrist)
            chunk = np.asarray(predicted.numpy() if hasattr(predicted, "numpy") else predicted,
                               dtype=float)
            if chunk.shape != (8, 7) or not np.isfinite(chunk).all():
                raise ValueError("Invalid learned worker output")
            queue = [chunk[index].copy() for index in range(8)]
            queries += 1

        normalized = np.asarray(queue.pop(0), dtype=float)
        action = denormalize_controller_action(np.clip(normalized, -1., 1.), action_stats)
        action = np.clip(action, -1., 1.).tolist()
        action[-1] = 1. if action[-1] > 0 else -1.
        row = {"step": env.steps, "obs": obs, "action": list(action),
               "action_source": "policy", "phase": "policy_correction"}
        transitions.append(row)
        obs, _, _, _ = env.step(action)
        bddl_success = bool(env._base_env()._check_success())
        qpos = np.asarray(obs["robot0_gripper_qpos"])
        gripper_open = bool(qpos[0] > .03 and qpos[1] < -.03)
        if bddl_success and gripper_open:
            verification_result = verify_terminal_placement(
                env, obs, frames, max_steps=step_cap, settle_steps=20,
                required_consecutive=5)
            obs = verification_result["obs"]
            events.append({"type": "policy_terminal_verification",
                           "success": verification_result["success"],
                           "reason": verification_result["reason"],
                           "evaluator_access": "evaluator_only"})
            stop_reason = verification_result["reason"]
            verification_result = {
                "success": verification_result["success"],
                "steps": verification_result["steps"],
                "reason": verification_result["reason"],
                "trace": verification_result["trace"],
            }
            return result(verification_result["success"])

    return result(False)


__all__ = ["continue_policy"]
