"""Privileged physical continuation for evaluating recovery from worker states.

This helper starts from the caller's live environment state. It does not reset,
replay task-condition interventions, or expose evaluator geometry to a policy.
"""
from __future__ import annotations

from typing import Any, Callable


def move_cup_to(env, target, phase, transitions, frames, callback, *, max_steps=80, require_elevated_hold=True, position_tolerance=.02):
    """Privileged object-position feedback; never infer success from arm motion."""
    import math
    for _ in range(max_steps):
        if env.steps >= min(env._rollout_max_steps, 500):
            return False
        current = env._position("red_coffee_mug_1")
        error = [float(target[i]) - current[i] for i in range(3)]
        if math.sqrt(sum(value * value for value in error)) <= position_tolerance:
            return bool(env._is_held()) if require_elevated_hold else True
        if require_elevated_hold and not env._is_held():
            return False
        action = [max(-.85, min(.85, error[i] / env._scale[i])) for i in range(3)]
        action += env._orientation_command() + [1.]
        env._transition(action, phase, transitions=transitions, callback=callback)
        frames.append(env._actor_observation()["agentview_image"])
    return False


def _continue_oracle(env: Any, callback: Callable[[dict[str, Any]], None] | None = None,
                    max_steps: int = 500, *, grasp_tolerance: float = .055, accept_held_after_timeout: bool = False, object_feedback_transport: bool = False) -> dict[str, Any]:
    """Physically regrasp if needed, place, and strictly verify a live worker state.

    ``max_steps`` is an absolute rollout cap, so prior worker actions count
    against the same budget. The optional callback receives each actual
    evaluator transition record before its action is applied.
    """
    from sep.terminal_verification import verify_terminal_placement

    if type(max_steps) is not int or not 1 <= max_steps <= 500:
        raise ValueError("max_steps must be an integer in [1, 500]")
    if not .01 <= grasp_tolerance <= .055:
        raise ValueError("grasp tolerance must be in [.01, .055] meters")
    start_step = env.steps
    if type(start_step) is not int or start_step < 0:
        raise ValueError("environment steps must be a non-negative integer")
    # Preserve an already stricter cap and never expand the environment's
    # existing total-step allowance.
    step_cap = min(max_steps, getattr(env, "_rollout_max_steps", 500), 500)
    env._rollout_max_steps = step_cap
    transitions: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    frames = []

    def result(success: bool, verification: dict | None = None) -> dict[str, Any]:
        return {"success": bool(success), "steps": env.steps,
                "steps_used": env.steps - start_step, "start_step": start_step,
                "step_cap": step_cap, "transitions": transitions, "events": events,
                "frames": frames,
                "terminal_verification": verification,
                "provenance": {
                    "kind": "privileged_physical_continuation",
                    "state_source": "caller_live_worker_environment",
                    "action_source": "evaluator_oracle_only",
                    "evaluator_geometry_used_for_policy_input": False,
                    "reset_or_condition_fault_replayed": False,
                    "physics_modified_or_state_teleported": False,
                    "total_rollout_step_cap": 500,
                    "grasp_tolerance_m": grasp_tolerance,
                    "accept_held_after_timeout": accept_held_after_timeout,
                    "object_feedback_transport": object_feedback_transport,
                    "object_feedback_rotation": "zero_relative_rotation" if object_feedback_transport else None,
                    "object_feedback_carry_waypoint_tolerance_m": .05 if object_feedback_transport else None,
                    "object_feedback_place_waypoint_tolerance_m": .02 if object_feedback_transport else None,
                    "object_feedback_carry_height_above_tray_m": .10 if object_feedback_transport else None,
                    "object_feedback_release_height_above_tray_m": .04 if object_feedback_transport else None,
                    "success_predicate": "20-step released_goal_state verification",
                    "claim_limit": "physical correction continuation only; not a complete dataset or efficacy result",
                }}

    if env.steps > step_cap:
        return result(False)
    held = bool(env._is_held())
    if not held:
        cup = env._position("red_coffee_mug_1")
        side = .015 if cup[0] > 0 else -.015
        attempts = ((.01, (side, 0.)), (-.01, (-side, 0.)), (.03, (side, 0.)))
        for attempt, (height, xy_offset) in enumerate(attempts, 1):
            if env.steps >= step_cap:
                break
            helper_held = bool(env._pickup(transitions, frames, callback,
                                    grasp_height_offset=height,
                                    grasp_xy_offset=xy_offset, grasp_tolerance=grasp_tolerance))
            observed_held = bool(env._is_held())
            held = helper_held or (accept_held_after_timeout and observed_held)
            events.append({"type": "physical_regrasp_attempt", "attempt": attempt,
                           "held": held, "helper_held": helper_held, "observed_held": observed_held,
                           "evaluator_access": "evaluator_only"})
            if held:
                break
            if env.steps < step_cap:
                env._hold(-1., 10, "correction_failed_grasp_open", transitions,
                          frames, callback)
        if not held:
            return result(False)

    if env.steps >= step_cap:
        return result(False)
    tray = env._position("wooden_tray_1")
    if object_feedback_transport:
        # Zero relative rotation during object feedback and release avoids
        # fighting a fixed wrist pose that the current grasp cannot reach.
        env._desired_eef_rotation = None
        carry = [tray[0], tray[1], tray[2] + .10]
        place = [tray[0], tray[1], tray[2] + .04]
        if not move_cup_to(env, carry, "object_feedback_transport", transitions, frames, callback,
                           position_tolerance=.05):
            return result(False)
        if not move_cup_to(env, place, "object_feedback_place", transitions, frames, callback,
                           require_elevated_hold=False):
            return result(False)
    else:
        carry = [tray[0], tray[1], tray[2] + .48]
        place = [tray[0], tray[1], tray[2] + .30]
        if not env._move_to(carry, "correction_transport", transitions, frames,
                            callback, grip=+1.):
            return result(False)
        if not env._move_to(place, "correction_place_position", transitions, frames,
                            callback, grip=+1.):
            return result(False)
    env._hold(-1., 18, "correction_release_and_settle", transitions, frames, callback)
    verification = verify_terminal_placement(env, env._actor_observation(), frames,
                                            max_steps=step_cap, settle_steps=20,
                                            required_consecutive=5)
    events.append({"type": "correction_terminal_verification",
                   "success": verification["success"], "reason": verification["reason"],
                   "evaluator_access": "evaluator_only"})
    return result(verification["success"], {
        "success": verification["success"], "steps": verification["steps"],
        "reason": verification["reason"], "trace": verification["trace"]})


def continue_oracle(env, callback=None, max_steps=500, *, position_only_motion=False, **kwargs):
    """Run the scoped teacher variant without changing the caller's helper methods."""
    if not position_only_motion:
        report = _continue_oracle(env, callback, max_steps, **kwargs)
        report["provenance"]["position_only_motion"] = False
        return report
    prior_instance_method = env.__dict__.get("_orientation_command")
    had_instance_method = "_orientation_command" in env.__dict__
    env._orientation_command = lambda: [0., 0., 0.]
    try:
        report = _continue_oracle(env, callback, max_steps, **kwargs)
        report["provenance"]["position_only_motion"] = True
        return report
    finally:
        if had_instance_method:
            env._orientation_command = prior_instance_method
        else:
            del env.__dict__["_orientation_command"]


__all__ = ["continue_oracle"]
