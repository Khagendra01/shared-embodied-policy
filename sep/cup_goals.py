"""Pure, opt-in high-level cup goal wording and versioned recovery IDs."""
from __future__ import annotations


RECOVERY_CUE = (
    "If the mug is not securely grasped, regrasp and lift it; then finish placing it on the wooden tray."
)
_MODES = {"original_task", "regrasp_then_finish_v1"}


def revised_worker_instruction(original_task: str,
                               mode: str = "original_task") -> str:
    """Return the original task or append the fixed regrasp-and-finish cue."""
    if not isinstance(original_task, str) or not original_task.strip():
        raise ValueError("original_task must be a non-empty string")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"mode must be one of {sorted(_MODES)}")
    if mode == "original_task":
        return original_task
    separator = "" if original_task[-1].isspace() else " "
    return original_task + separator + RECOVERY_CUE


def recovery_goal_id(original_goal_id: str, revision: int) -> str:
    """Name a recovery subgoal while retaining the original goal ID and revision."""
    if not isinstance(original_goal_id, str) or not original_goal_id.strip():
        raise ValueError("original_goal_id must be a non-empty string")
    if type(revision) is not int or revision < 1:
        raise ValueError("revision must be a positive integer")
    return f"{original_goal_id}#revision-{revision}"


__all__ = ["RECOVERY_CUE", "revised_worker_instruction", "recovery_goal_id"]
