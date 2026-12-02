"""Strict formatter and index helpers for bounded actor-visible history."""
from __future__ import annotations

import math


ACTOR_HISTORY_VERSION = "actor_window8_v1"
HISTORY_STEPS = 8
_FIELDS = {"version", "physical_steps_ago", "image_path", "wrist_image_path",
           "proprio", "recent_controller_actions"}


def history_indices(index: int, window: int = HISTORY_STEPS) -> tuple[int, list[int]]:
    """Return oldest retained observation index and intervening action indices.

    The interval is [max(0, index-window), index), so the current action and
    every future transition are excluded. This pilot intentionally supports
    only the declared eight-step window.
    """
    if type(index) is not int or index < 0:
        raise ValueError("transition index must be a non-negative integer")
    if type(window) is not int or window != HISTORY_STEPS:
        raise ValueError("actor history window must be exactly 8 steps")
    start = max(0, index - window)
    return start, list(range(start, index))


def validate_actor_history(history: dict) -> dict:
    """Validate and return only the declared, actor-visible history fields."""
    if not isinstance(history, dict) or set(history) != _FIELDS:
        raise ValueError("actor_history must contain exactly the declared allowlisted fields")
    if history["version"] != ACTOR_HISTORY_VERSION:
        raise ValueError("unsupported actor_history version")
    offset = history["physical_steps_ago"]
    if type(offset) is not int or not 0 <= offset <= HISTORY_STEPS:
        raise ValueError("physical_steps_ago must be an integer from 0 through 8")
    for key in ("image_path", "wrist_image_path"):
        if not isinstance(history[key], str) or not history[key]:
            raise ValueError(f"{key} must be a non-empty path")
    proprio = history["proprio"]
    if (not isinstance(proprio, list) or len(proprio) != 8 or
            any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in proprio)):
        raise ValueError("history proprio must contain 8 finite raw values")
    actions = history["recent_controller_actions"]
    if not isinstance(actions, list) or len(actions) > HISTORY_STEPS:
        raise ValueError("recent_controller_actions must contain at most 8 commands")
    for action in actions:
        if (not isinstance(action, list) or len(action) != 7 or
                any(type(v) not in (int, float) or not math.isfinite(float(v)) or abs(float(v)) > 1.000001
                    for v in action)):
            raise ValueError("each recent controller action must be 7 finite values in [-1, 1]")
    if len(actions) != offset:
        raise ValueError("history action count must equal physical_steps_ago")
    return {key: history[key] for key in _FIELDS}


def history_prompt(instruction: str, history: dict) -> str:
    """Format actor history as text; image paths and unknown fields never enter prompt."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be non-empty text")
    item = validate_actor_history(history)
    proprio = ", ".join(f"{float(v):.4f}" for v in item["proprio"])
    commands = "\n".join(
        f"  {i + 1}: " + ", ".join(f"{float(v):.4f}" for v in action)
        for i, action in enumerate(item["recent_controller_actions"]))
    if not commands:
        commands = "  none"
    return (f"{instruction.strip()}\n\nActor history (past only):\n"
            "Images supplied in order: current external, current wrist, prior external, prior wrist.\n"
            f"Prior observation: {item['physical_steps_ago']} physical steps before current.\n"
            f"Prior raw proprio (8 values): {proprio}.\n"
            f"Executed controller commands since that observation, oldest first:\n{commands}\n"
            "Use this history as context; predict actions for the current observation.")
