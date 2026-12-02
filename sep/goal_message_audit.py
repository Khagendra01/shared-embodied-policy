"""Audit trace ordering and content for worker task-instruction revisions."""
from __future__ import annotations

from typing import Any

from sep.cup_goals import recovery_goal_id, revised_worker_instruction


_ORIGINAL_GOAL_ID = "cup-to-tray-original-goal"
_UPDATE_FIELDS = {
    "type", "step", "source_decision", "revision_goal_mode", "goal_id",
    "subgoal_revision", "prior_task_language", "task_language",
    "ultimate_task_language", "authority",
}
_QUERY_FIELDS = {
    "type", "step", "query_index", "occluded", "task_language",
    "ultimate_task_language", "goal_id", "subgoal_revision",
    "from_joint_checkpoint_forward", "executor_state",
}


def audit_goal_messages(episode: dict, trace: list[dict]) -> dict:
    """Return ``check_count`` and trace/report consistency failures.

    Older reports with no goal-message metadata remain unaudited (zero checks),
    unless they contain a purported instruction-update event.
    """
    failures: list[str] = []
    checks = 0

    def check(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(message)

    if not isinstance(episode, dict) or not isinstance(trace, list):
        return {"check_count": 0, "failures": ["episode must be a mapping and trace a list"]}

    updates = [row for row in trace if isinstance(row, dict) and row.get("type") == "goal_instruction_update"]
    declared = any(key in episode for key in (
        "revision_goal_mode", "ultimate_task_language", "final_worker_task_language",
        "goal_instruction_updates",
    ))
    if not declared and not updates:
        return {"check_count": 0, "failures": []}

    mode = episode.get("revision_goal_mode", "original_task")
    original = episode.get("ultimate_task_language")
    check(isinstance(mode, str) and mode in {"original_task", "regrasp_then_finish_v1"},
          "unsupported revision_goal_mode")
    check(isinstance(original, str) and bool(original.strip()), "missing ultimate_task_language")
    if not isinstance(original, str) or not original.strip():
        original = ""
    try:
        expected_cue = revised_worker_instruction(original, mode) if original else ""
    except (TypeError, ValueError):
        expected_cue = ""

    if episode.get("mode") == "worker_only":
        check(not updates, "worker_only episode cannot contain goal instruction updates")
        check(episode.get("goal_instruction_updates", 0) == 0,
              "worker_only report must declare zero goal instruction updates")
        check(episode.get("final_worker_task_language", original) == original,
              "worker_only final instruction must remain the original task")

    active_instruction = original
    active_goal = _ORIGINAL_GOAL_ID
    active_revision = 1
    applied_revision: tuple[str, int] | None = None
    pending_revised_query = False
    observed_updates = 0
    for index, row in enumerate(trace):
        if not isinstance(row, dict):
            continue
        row_type = row.get("type")
        if row_type == "executor_event" and row.get("kind") == "goal_revised" and row.get("outcome") == "applied":
            if episode.get("mode") == "worker_only":
                check(False, f"worker_only trace {index} cannot contain an applied REVISE")
            if mode == "regrasp_then_finish_v1" and applied_revision is not None:
                check(False, f"applied REVISE at trace {index} arrived before prior instruction update")
            rev = row.get("subgoal_revision")
            gid = row.get("goal_id")
            check(type(rev) is int and rev == active_revision + 1,
                  f"executor event {index} has nonsequential revision")
            if type(rev) is int and rev == active_revision + 1:
                expected_goal = (recovery_goal_id(_ORIGINAL_GOAL_ID, rev)
                                 if mode == "regrasp_then_finish_v1" else _ORIGINAL_GOAL_ID)
                check(gid == expected_goal, f"executor event {index} has unexpected goal ID")
                active_revision, active_goal = rev, gid
                applied_revision = (gid, rev)
        elif row_type == "goal_instruction_update":
            observed_updates += 1
            check(set(row).issubset(_UPDATE_FIELDS),
                  f"instruction update {index} contains non-message or evaluator fields")
            check(row.get("source_decision") == "REVISE", f"instruction update {index} lacks REVISE source")
            check(row.get("revision_goal_mode") == "regrasp_then_finish_v1",
                  f"instruction update {index} has unsupported update mode")
            check(applied_revision is not None, f"instruction update {index} has no preceding applied REVISE")
            check(row.get("authority") == "goal_only", f"instruction update {index} exceeds goal-only authority")
            check(row.get("ultimate_task_language") == original,
                  f"instruction update {index} changed ultimate task language")
            check(row.get("prior_task_language") == active_instruction,
                  f"instruction update {index} prior language does not match active instruction")
            check(row.get("task_language") == expected_cue,
                  f"instruction update {index} does not use the exact recovery template")
            check((row.get("goal_id"), row.get("subgoal_revision")) == applied_revision,
                  f"instruction update {index} does not match applied goal revision")
            if applied_revision is not None and row.get("task_language") == expected_cue:
                active_instruction = expected_cue
                pending_revised_query = True
            applied_revision = None
        elif row_type == "worker_query" and declared:
            check(set(row).issubset(_QUERY_FIELDS),
                  f"worker query {index} contains non-message or evaluator fields")
            check(row.get("task_language") == active_instruction,
                  f"worker query {index} instruction does not match active instruction")
            check(row.get("ultimate_task_language", original) == original,
                  f"worker query {index} changed ultimate task language")
            if episode.get("mode") == "worker_only":
                check(row.get("goal_id", _ORIGINAL_GOAL_ID) == _ORIGINAL_GOAL_ID,
                      f"worker query {index} has unexpected worker-only goal ID")
                check(row.get("subgoal_revision", 0) == 0,
                      f"worker query {index} has unexpected worker-only revision")
            else:
                if mode == "regrasp_then_finish_v1" and applied_revision is not None:
                    check(False, f"worker query {index} occurred before required instruction update")
                check(row.get("goal_id", active_goal) == active_goal,
                      f"worker query {index} goal ID does not match active goal")
                check(row.get("subgoal_revision", active_revision) == active_revision,
                      f"worker query {index} revision does not match active revision")
                if pending_revised_query:
                    check(row.get("task_language") == expected_cue and
                          row.get("goal_id") == active_goal and
                          row.get("subgoal_revision") == active_revision,
                          f"worker query {index} after instruction update does not use revised goal")
                    pending_revised_query = False

    if pending_revised_query:
        check(False, "instruction update is not followed by a worker query under the revised goal")
    if mode == "regrasp_then_finish_v1" and applied_revision is not None:
        check(False, "applied REVISE has no matching goal instruction update")

    check(episode.get("goal_instruction_updates", observed_updates) == observed_updates,
          "reported goal_instruction_updates does not match trace")
    check(episode.get("final_worker_task_language", active_instruction) == active_instruction,
          "final_worker_task_language does not match active instruction")
    if mode == "original_task":
        check(observed_updates == 0, "original_task mode cannot update worker instructions")
        check(active_instruction == original, "original_task mode must preserve the original instruction")
    return {"check_count": checks, "failures": failures}


__all__ = ["audit_goal_messages"]
