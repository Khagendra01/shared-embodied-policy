"""Read-only consistency audit for the bounded cup checkpoint pilot artifacts.

This checks artifact bookkeeping and trace-level invariants. It does not assess
policy efficacy, architecture, or simulator/physics correctness.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sep.goal_message_audit import audit_goal_messages


EXPECTED_MODES = {"worker_only", "learned_checkpoint", "oracle_checkpoint"}
SUPPORTED_MODES = EXPECTED_MODES | {"scripted_visual", "single_context"}
EXPECTED_CONDITIONS = {"clean", "recoverable_slip", "ambiguous"}
TOLERANCE = 1e-8


def accepted_checkpoint_has_fresh_evidence(requested_at: str, decision_at: str,
                                           evidence: list[dict[str, Any]]) -> bool:
    """True iff some evidence is strictly newer than request and no later than decision."""
    try:
        from datetime import datetime
        request = datetime.fromisoformat(requested_at)
        decision = datetime.fromisoformat(decision_at)
        if request.tzinfo is None or decision.tzinfo is None or decision < request:
            return False
        for item in evidence:
            observed = datetime.fromisoformat(str(item["observed_at"]))
            if observed.tzinfo is not None and request < observed <= decision:
                return True
    except (ValueError, TypeError, KeyError):
        return False
    return False


def physical_actions(trace: list[dict[str, Any]]) -> dict[int, list[float]]:
    """Build one-based physical-step action map; terminal rows are pre-action indexed."""
    result: dict[int, list[float]] = {}
    for row in trace:
        kind = row.get("type")
        if kind == "physical_transition":
            step = row.get("step")
        elif kind == "terminal_verification":
            step = row.get("step")
            if type(step) is int:
                step += 1
        else:
            continue
        if type(step) is int and isinstance(row.get("executed_action"), list):
            result[step] = row["executed_action"]
    return result


def _near(a: Any, b: Any) -> bool:
    return (isinstance(a, (int, float)) and isinstance(b, (int, float)) and
            math.isfinite(float(a)) and math.isfinite(float(b)) and
            abs(float(a) - float(b)) <= TOLERANCE)


def audit_checkpoint_matrix(report_path: str | Path, *,
                            expected_modes: set[str] | None = None) -> dict[str, Any]:
    modes = EXPECTED_MODES if expected_modes is None else set(expected_modes)
    if not modes or not modes <= SUPPORTED_MODES:
        raise ValueError(f"expected_modes must be a nonempty subset of {sorted(SUPPORTED_MODES)}")
    path = Path(report_path)
    failures: list[str] = []
    checks = 0

    def check(ok: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(message)

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"check_count": 1, "failures": [f"cannot read matrix: {exc}"],
                "passed": False, "summary": "Matrix could not be read."}
    raw_episodes = report.get("episodes", [])
    expected_count = len(modes) * len(EXPECTED_CONDITIONS)
    expected_count_message = "expected 9 episodes" if expected_modes is None else f"expected {expected_count} episodes"
    check(isinstance(raw_episodes, list) and len(raw_episodes) == expected_count,
          f"{expected_count_message}, found {len(raw_episodes) if isinstance(raw_episodes, list) else 'non-list'}")
    episodes = raw_episodes if isinstance(raw_episodes, list) else []
    keys = [(e.get("mode"), e.get("condition")) for e in episodes if isinstance(e, dict)]
    check(len(keys) == expected_count and len(set(keys)) == expected_count and
          set(keys) == {(m, c) for m in modes for c in EXPECTED_CONDITIONS},
          "episode mode/condition matrix is incomplete or duplicated")

    base = Path(report.get("artifact_path", path.parent))
    episode_data: dict[tuple[str, str], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for episode in episodes:
        if not isinstance(episode, dict):
            continue
        mode, condition = episode.get("mode"), episode.get("condition")
        label = f"{mode}/{condition}"
        trace_path = Path(episode.get("trace_path", ""))
        if not trace_path.is_absolute():
            trace_path = base / trace_path
        rows: list[dict[str, Any]] = []
        try:
            with trace_path.open(encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    row = json.loads(line)
                    if isinstance(row, dict):
                        rows.append(row)
                    else:
                        failures.append(f"{label}: trace line {line_no} is not an object")
        except (OSError, json.JSONDecodeError) as exc:
            check(False, f"{label}: cannot read trace {trace_path}: {exc}")
            continue
        episode_data[(mode, condition)] = (episode, rows)
        transitions = [r for r in rows if r.get("type") == "physical_transition"]
        terminals = [r for r in rows if r.get("type") == "terminal_verification"]
        actions = physical_actions(rows)
        goal_audit = audit_goal_messages(episode, rows)
        checks += goal_audit["check_count"]
        failures.extend(f"{label}: {message}" for message in goal_audit["failures"])
        n = episode.get("physical_steps")
        check(type(n) is int and n == len(transitions) + len(terminals),
              f"{label}: report physical_steps disagrees with trace action rows")
        step_numbers = [r.get("step") for r in transitions]
        terminal_numbers = [r.get("step") + 1 for r in terminals if type(r.get("step")) is int]
        combined = step_numbers + terminal_numbers
        check(type(n) is int and all(type(step) is int for step in combined) and
              sorted(combined) == list(range(1, n + 1)),
              f"{label}: physical action indexes are not exactly 1..physical_steps")
        check(len(actions) == len(combined), f"{label}: missing or duplicate physical action rows")
        check(all(isinstance(a, list) and len(a) == 7 and
                  all(isinstance(x, (int, float)) and math.isfinite(float(x)) and abs(float(x)) <= 1.0
                      for x in a) for a in actions.values()),
              f"{label}: an executed action is not seven finite values bounded to [-1,1]")

        state = "READY"
        for row in rows:
            if row.get("type") == "executor_event":
                state = row.get("state", state)
            if row.get("type") == "physical_transition" and row.get("phase") == "worker":
                check(state != "BLOCKED", f"{label}: worker action at step {row.get('step')} while executor BLOCKED")

        requests = {r.get("checkpoint_id"): r for r in rows
                    if r.get("type") == "executor_event" and r.get("kind") == "checkpoint_requested"}
        for event in (r for r in rows if r.get("type") == "executor_event" and
                      r.get("kind") == "checkpoint_acceptance" and r.get("outcome") == "accepted"):
            request = requests.get(event.get("checkpoint_id"))
            fresh = request is not None and accepted_checkpoint_has_fresh_evidence(
                request.get("timestamp", ""), event.get("timestamp", ""), event.get("evidence", []))
            check(bool(fresh), f"{label}: accepted checkpoint {event.get('checkpoint_id')} lacks post-request evidence before decision")
            check(request is not None and request.get("subgoal_revision") == event.get("subgoal_revision"),
                  f"{label}: accepted checkpoint uses a stale subgoal revision")
        if mode == "single_context":
            joint_events = [r for r in rows if r.get("type") == "joint_checkpoint_query"]
            if "supervisor_queries" in episode:
                check(type(episode["supervisor_queries"]) is int and
                      episode["supervisor_queries"] == len(joint_events),
                      f"{label}: supervisor_queries disagrees with joint checkpoint query events")
            latest_joint_decisions: dict[tuple[Any, Any], str] = {}
            joint_executor_state = "READY"
            for row in rows:
                kind = row.get("type")
                if kind == "executor_event":
                    joint_executor_state = row.get("state", joint_executor_state)
                if kind == "joint_checkpoint_query":
                    decision = row.get("decision")
                    retained = row.get("motor_chunk_retained")
                    candidate = row.get("normalized_candidate")
                    check(isinstance(decision, str) and decision in {"ACCEPT", "REVISE", "WAIT", "VERIFY"},
                          f"{label}: joint checkpoint query has an invalid decision")
                    check(type(row.get("transformer_forward_calls")) is int and
                          row["transformer_forward_calls"] == 1,
                          f"{label}: joint checkpoint query did not use exactly one transformer forward")
                    check(type(retained) is bool and retained is (decision == "ACCEPT"),
                          f"{label}: motor chunk retention disagrees with joint decision")
                    valid_candidate = (isinstance(candidate, list) and len(candidate) == 8 and
                        all(isinstance(action, list) and len(action) == 7 and
                            all(type(value) in (int, float) and math.isfinite(float(value))
                                for value in action) for action in candidate))
                    check(valid_candidate,
                          f"{label}: joint checkpoint normalized_candidate is not finite 8x7")
                    step, revision = row.get("step"), row.get("subgoal_revision")
                    check(type(step) is int and type(revision) is int,
                          f"{label}: joint checkpoint query lacks integer step/revision")
                    key = (step if type(step) is int else None,
                           revision if type(revision) is int else None)
                    latest_joint_decisions[key] = decision
                elif kind == "worker_query" and row.get("from_joint_checkpoint_forward") is True:
                    step, revision = row.get("step"), row.get("subgoal_revision")
                    check(type(step) is int and type(revision) is int,
                          f"{label}: joint-forward worker query lacks integer step/revision")
                    key = (step if type(step) is int else None,
                           revision if type(revision) is int else None)
                    check(latest_joint_decisions.get(key) == "ACCEPT",
                          f"{label}: joint-forward worker query lacks a preceding ACCEPT at the same step/revision")
                    state = row.get("executor_state", row.get("state", joint_executor_state))
                    admitted = (isinstance(state, str) and state in {"READY", "RUNNING", "ADMITTED"}
                                if state is not None
                                else row.get("executor_state_admitted") is True)
                    check(admitted and joint_executor_state in {"READY", "RUNNING"},
                          f"{label}: joint-forward worker query ran without an admitted executor state")
            if "supervisor_queries" not in episode and not joint_events:
                # Older and not-yet-exercised single_context fixtures mean zero queries.
                pass
        check(bool(episode.get("success")) == (episode.get("status") == "success"),
              f"{label}: success flag and status disagree")
        if episode.get("success") or episode.get("status") == "success":
            term = episode.get("terminal_verification") or {}
            check(term.get("steps") == 20 and len(terminals) == 20,
                  f"{label}: stable-success report lacks 20 terminal verification steps")
            check(bool(term.get("success")) and all(
                r.get("bddl_success") is True and r.get("gripper_open") is True and
                r.get("gripper_mug_contact") is False for r in terminals[-5:]),
                f"{label}: final five terminal states are not BDDL true/open/no mug contact")
        if condition == "recoverable_slip":
            labels = episode.get("fault_evaluator_labels") or {}
            check(labels.get("held_before") is True and labels.get("held_after") is False and
                  labels.get("fault_valid") is True, f"{label}: slip evaluator labels invalid")
            slip = [r for r in transitions if r.get("phase") in
                    {"recoverable_slip_open", "recoverable_slip_settle"}]
            check(len(slip) == 14 and sum(r.get("phase") == "recoverable_slip_open" for r in slip) == 6 and
                  all(r.get("executed_action") == [0, 0, 0, 0, 0, 0, -1] for r in slip),
                  f"{label}: slip actions are not 14 open-grip zero-motion actions")

    for condition in EXPECTED_CONDITIONS:
        cohort = [episode_data.get((mode, condition)) for mode in sorted(modes)]
        if any(item is None for item in cohort):
            continue
        episodes_c = [item[0] for item in cohort if item]
        checksums = {e.get("initial_actor_proprio_sha256") for e in episodes_c}
        triggers = {e.get("first_trigger_physical_step") for e in episodes_c}
        check(len(checksums) == 1 and None not in checksums,
              f"{condition}: initial actor proprio checksums differ across modes")
        check(len(triggers) == 1 and None not in triggers,
              f"{condition}: first trigger steps differ across modes")
        trigger = episodes_c[0].get("first_trigger_physical_step")
        maps = [physical_actions(item[1]) for item in cohort if item]
        if type(trigger) is int and len(maps) == len(modes):
            check(all(all(step in m for step in range(1, trigger + 1)) for m in maps) and
                  all(_near(maps[0][step][i], other[step][i])
                      for other in maps[1:] for step in range(1, trigger + 1) for i in range(7)),
                  f"{condition}: executed action prefix through first trigger differs across modes")
        if condition == "recoverable_slip" and len(maps) == len(modes):
            slips = [[(r.get("step"), r.get("executed_action")) for r in item[1]
                      if r.get("type") == "physical_transition" and
                      r.get("phase") in {"recoverable_slip_open", "recoverable_slip_settle"}]
                     for item in cohort if item]
            check(all(slips[0] == other for other in slips[1:]),
                  "recoverable_slip: forced-drop actions differ across modes")

    summary = (f"Audited {checks} artifact consistency checks across {len(episode_data)} readable episodes; "
               f"{len(failures)} failures. This is not evidence of efficacy or independent physics correctness.")
    return {"check_count": checks, "failures": failures, "passed": not failures, "summary": summary}
