"""Independently audit downloaded baseline and checkpoint-pilot artifacts.

Uses only the Python standard library. Missing inputs and malformed evidence are
reported as failures; no unavailable artifact is silently omitted.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any


ACTION_TYPES = {"executed_action", "pilot_action", "injected_action"}
REQUIRED_CONDITIONS = {"worker_only-clean", "oracle-clean", "worker_only-slip", "oracle-slip"}


class Auditor:
    def __init__(self, runs_root: Path):
        self.runs_root = runs_root
        self.issues: list[str] = []
        self.checks: list[dict[str, Any]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append({"name": name, "passed": bool(ok), "detail": detail})
        if not ok:
            self.issues.append(f"{name}: {detail or 'check failed'}")

    def require_file(self, path: Path, label: str) -> bool:
        ok = path.is_file() and path.stat().st_size > 0
        self.check(label, ok, str(path) if not ok else "present and nonempty")
        return ok

    @staticmethod
    def read_json(path: Path) -> dict[str, Any]:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON object in {path}")
        return value

    @staticmethod
    def read_jsonl(path: Path) -> list[dict[str, Any]]:
        rows = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected JSON object")
                rows.append(row)
        return rows

    @staticmethod
    def finite_vector(value: Any, length: int) -> bool:
        return (isinstance(value, list) and len(value) == length
                and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                        and math.isfinite(float(x)) for x in value))

    @staticmethod
    def png_dimensions(path: Path) -> tuple[int, int]:
        with path.open("rb") as stream:
            header = stream.read(24)
        if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
            raise ValueError(f"invalid PNG header: {path}")
        width, height = struct.unpack(">II", header[16:24])
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid PNG dimensions: {path}")
        return width, height

    @staticmethod
    def artifact_run_dir(report: dict[str, Any]) -> str:
        artifact_path = report.get("artifact_path")
        if not isinstance(artifact_path, str) or not artifact_path:
            raise ValueError("report has no artifact_path")
        return Path(artifact_path.rstrip("/")).name

    def audit_episode(self, report: dict[str, Any], episode: dict[str, Any],
                      label: str, *, pilot: bool) -> dict[str, Any] | None:
        episode_id = episode.get("episode_id")
        run_name = self.artifact_run_dir(report)
        if not isinstance(episode_id, str) or not episode_id:
            self.check(f"{label}:episode_id", False, "missing episode_id")
            return None
        ep_dir = self.runs_root / run_name / "episodes" / episode_id
        artifacts = episode.get("artifacts")
        if not isinstance(artifacts, dict):
            self.check(f"{label}:{episode_id}:artifacts", False, "missing artifacts map")
            return None

        resolved: dict[str, Path] = {}
        for name in ("actions", "evaluator_state", "initial_state", "first_frame", "last_frame", "video"):
            remote = artifacts.get(name)
            local_name = {"evaluator_state": "eval-state.jsonl", "first_frame": "first.png",
                          "last_frame": "last.png", "video": "rollout.mp4"}.get(name)
            path = ep_dir / (local_name or (Path(str(remote)).name if remote else ""))
            if not remote:
                self.check(f"{label}:{episode_id}:{name}", False, "artifact path absent from report")
                continue
            if self.require_file(path, f"{label}:{episode_id}:{name}"):
                resolved[name] = path
        if pilot:
            remote = artifacts.get("pilot_events")
            path = ep_dir / (Path(str(remote)).name if remote else "pilot-events.jsonl")
            if not remote:
                self.check(f"{label}:{episode_id}:pilot_events_file", False,
                           "pilot-events.jsonl path absent from report")
            elif self.require_file(path, f"{label}:{episode_id}:pilot_events_file"):
                resolved["pilot_events"] = path
        for name in ("first_frame", "last_frame"):
            if name in resolved:
                try:
                    dims = self.png_dimensions(resolved[name])
                    self.check(f"{label}:{episode_id}:{name}_dimensions", True, f"{dims[0]}x{dims[1]}")
                except (OSError, ValueError, struct.error) as exc:
                    self.check(f"{label}:{episode_id}:{name}_dimensions", False, str(exc))

        if "actions" not in resolved or "evaluator_state" not in resolved:
            return None
        try:
            action_rows = self.read_jsonl(resolved["actions"])
            eval_rows = self.read_jsonl(resolved["evaluator_state"])
            pilot_file_rows = self.read_jsonl(resolved["pilot_events"]) if pilot and "pilot_events" in resolved else []
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.check(f"{label}:{episode_id}:jsonl_parse", False, str(exc))
            return None

        physical = [row for row in action_rows if row.get("type") in ACTION_TYPES]
        steps = episode.get("steps")
        self.check(f"{label}:{episode_id}:step_count",
                   isinstance(steps, int) and len(physical) == steps,
                   f"report={steps}, executed+injected records={len(physical)}")
        action_steps = [row.get("step") for row in physical]
        self.check(f"{label}:{episode_id}:action_steps",
                   all(type(step) is int for step in action_steps)
                   and len(action_steps) == len(set(action_steps))
                   and sorted(action_steps) == list(range(steps if isinstance(steps, int) else -1)),
                   f"expected unique indices 0..steps-1; got count={len(action_steps)}")
        valid_actions = True
        for row in physical:
            for key in ("raw_action", "executed_action"):
                if not self.finite_vector(row.get(key), 7):
                    valid_actions = False
        self.check(f"{label}:{episode_id}:action_vectors", valid_actions,
                   "every executed/injected action must contain finite raw and executed 7-vectors")

        chunk_ok = True
        chunks = [row for row in action_rows if row.get("type") == "policy_chunk"]
        if not chunks:
            chunk_ok = False
        for row in chunks:
            chunk = row.get("raw_policy_chunk")
            if not isinstance(chunk, list) or not chunk or any(not self.finite_vector(v, 7) for v in chunk):
                chunk_ok = False
        self.check(f"{label}:{episode_id}:policy_chunks", chunk_ok,
                   f"{len(chunks)} chunks; every chunk must contain finite 7-vectors")

        state_meta = next((row for row in eval_rows if row.get("type") == "metadata"), None)
        self.check(f"{label}:{episode_id}:evaluator_state_label",
                   bool(state_meta and state_meta.get("access") == "evaluator_only"),
                   "evaluator state must be explicitly labeled evaluator_only")

        pilot_events = episode.get("pilot_events", [])
        if not isinstance(pilot_events, list):
            self.check(f"{label}:{episode_id}:pilot_events", False, "pilot_events must be a list")
            pilot_events = []
        if pilot:
            event_types = {"lift_trigger", "injected_action", "slip_injection", "checkpoint",
                           "worker_verification_skipped", "verification_limit"}
            jsonl_events = [row for row in pilot_file_rows if row.get("type") in event_types]
            self.check(f"{label}:{episode_id}:pilot_report_matches_jsonl",
                       pilot_events == jsonl_events,
                       "embedded report pilot_events differ from pilot-events.jsonl")
            pilot_events = jsonl_events
            executor_events = [row for row in pilot_file_rows if row.get("type") == "executor_event"]
            checkpoints = [event for event in pilot_events if event.get("type") == "checkpoint"]
            for event in checkpoints:
                self.check(f"{label}:{episode_id}:checkpoint_label:{len(self.checks)}",
                           event.get("evidence_access") == "evaluator_only",
                           "checkpoint evidence must be labeled evaluator_only")
            if report.get("pilot_mode") == "worker_only":
                self.check(f"{label}:{episode_id}:worker_no_gt_decisions",
                           not checkpoints and all("decision" not in event and "held" not in event
                                                   for event in pilot_events),
                           "worker-only report exposed a ground-truth checkpoint decision")
                for row in action_rows:
                    self.check(f"{label}:{episode_id}:worker_action_no_gt_labels:{row.get('step')}",
                               not any(key in row for key in ("held", "decision", "bowl_position")),
                               "worker action log includes a ground-truth decision/label")
            else:
                self.audit_ground_truth_first_checks(label, episode_id, action_rows, eval_rows,
                                                     pilot_events, checkpoints)
                self.audit_executor_transitions(label, episode_id, executor_events,
                                                [event.get("decision") for event in checkpoints])
        else:
            executor_events = []
        return {"episode_id": episode_id, "steps": steps,
                "success": episode.get("success"),
                "interventions": episode.get("interventions", 0),
                "timing": {k: episode.get(k) for k in (
                    "latency_p50_s", "latency_p95_s", "sensor_to_command_p50_s",
                    "sensor_to_command_p95_s", "episode_wallclock_s")},
                "pilot_events": pilot_events,
                "executor_events": executor_events,
                "actions": action_rows,
                "eval_state": eval_rows}

    def audit_executor_transitions(self, label: str, episode_id: str,
                                   events: list[dict[str, Any]], reported_decisions: list[Any]) -> None:
        active: dict[str, Any] | None = None
        transitions = []
        valid = True
        failures = []
        for event in events:
            kind = event.get("kind")
            decision = event.get("decision")
            if kind == "checkpoint_requested":
                if event.get("state") != "BLOCKED" or not event.get("checkpoint_id") or active is not None:
                    valid = False
                    failures.append(f"invalid/overlapping request: {event}")
                    continue
                active = event
                continue
            if kind == "checkpoint_acceptance":
                good = bool(active and event.get("checkpoint_id") == active.get("checkpoint_id")
                            and event.get("subgoal_revision") == active.get("subgoal_revision")
                            and event.get("state") == "RUNNING"
                            and event.get("outcome") == "accepted" and decision == "ACCEPT")
                if good:
                    try:
                        request_time = datetime.fromisoformat(active["timestamp"])
                        if request_time.tzinfo is None:
                            raise ValueError("request timestamp is not timezone-aware")
                        evidence_rows = event.get("evidence", [])
                        good = bool(evidence_rows)
                        for evidence in evidence_rows:
                            observed_at = datetime.fromisoformat(evidence.get("observed_at", ""))
                            good = good and observed_at.tzinfo is not None and observed_at > request_time
                    except (TypeError, KeyError, ValueError):
                        good = False
                if not good:
                    valid = False
                    failures.append(f"ACCEPT lacks matching block/fresh evidence or RUNNING state: {event}")
                transitions.append(decision)
                active = None
            elif kind == "goal_revised" and decision == "REVISE":
                good = bool(active and event.get("state") == "READY"
                            and event.get("outcome") == "applied"
                            and event.get("subgoal_revision") == active.get("subgoal_revision", -1) + 1
                            and event.get("checkpoint_id") is None)
                if not good:
                    valid = False
                    failures.append(f"REVISE lacks matching blocked request or READY revision transition: {event}")
                transitions.append(decision)
                active = None
        valid = valid and active is None and transitions == reported_decisions
        self.check(f"{label}:{episode_id}:executor_transitions", valid,
                   "; ".join(failures) or f"executor={transitions}, report={reported_decisions}, active={active}")

    def audit_ground_truth_first_checks(self, label: str, episode_id: str,
                                       actions: list[dict[str, Any]], eval_rows: list[dict[str, Any]],
                                       pilot_events: list[dict[str, Any]],
                                       checkpoints: list[dict[str, Any]]) -> None:
        states = {row.get("step"): row for row in eval_rows if row.get("type") == "observation_state"
                  and type(row.get("step")) is int}
        initial = states.get(0, {}).get("lowdim", {})
        bowl0 = initial.get("akita_black_bowl_1_pos") if isinstance(initial, dict) else None
        self.check(f"{label}:{episode_id}:initial_bowl_z",
                   self.finite_vector(bowl0, 3), "step 0 evaluator state must include initial bowl position")
        hooks = [row for row in actions if row.get("type") == "pilot_hook"]
        self.check(f"{label}:{episode_id}:checkpoint_hook_map", len(hooks) >= len(checkpoints),
                   f"{len(checkpoints)} checkpoint decisions, {len(hooks)} pilot hooks")
        if not self.finite_vector(bowl0, 3):
            return
        for index, event in enumerate(checkpoints):
            if index >= len(hooks):
                break
            step = hooks[index].get("step")
            state = states.get(step)
            lowdim = state.get("lowdim", {}) if state else {}
            bowl = lowdim.get("akita_black_bowl_1_pos") if isinstance(lowdim, dict) else None
            eef = lowdim.get("robot0_eef_pos") if isinstance(lowdim, dict) else None
            ok = self.finite_vector(bowl, 3) and self.finite_vector(eef, 3)
            held = False
            if ok:
                held = (bowl[2] >= bowl0[2] + 0.02
                        and math.dist(bowl, eef) < 0.12)
            self.check(f"{label}:{episode_id}:ground_truth_decision_{index}",
                       bool(ok and event.get("held") == held
                            and event.get("decision") == ("ACCEPT" if held else "REVISE")),
                       f"hook step={step}; computed held={held}; report held={event.get('held')} decision={event.get('decision')}")


def summarize_condition(auditor: Auditor, name: str, report: dict[str, Any], runs_root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    episodes = report.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        auditor.check(f"{name}:episodes", False, "missing/empty episode list")
        return {}, {}
    details: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        detail = auditor.audit_episode(report, episode, name, pilot=True)
        if detail:
            details[detail["episode_id"]] = detail
    injected = {}
    for detail in details.values():
        entries = [event for event in detail["pilot_events"] if event.get("type") == "injected_action"]
        injected[detail["episode_id"]] = [
            (event.get("step_offset"), event.get("raw_action"), event.get("executed_action"))
            for event in entries]
        injected_labels = all(event.get("evaluator_access") == "evaluator_only" for event in entries)
        auditor.check(f"{name}:{detail['episode_id']}:injection_label", injected_labels,
                      "injected action events must be labeled evaluator_only")
        action_entries = [row for row in detail.get("actions", [])
                          if row.get("type") in {"pilot_action", "injected_action"}]
        schedule = [(row.get("step"), row.get("step_offset"), row.get("raw_action"),
                     row.get("executed_action")) for row in action_entries]
        expected_schedule = [(row.get("step"), event.get("step_offset"), event.get("raw_action"),
                              event.get("executed_action"))
                             for event, row in zip(entries, action_entries)]
        auditor.check(f"{name}:{detail['episode_id']}:injection_action_log_match",
                      len(entries) == len(action_entries) and schedule == expected_schedule,
                      f"pilot events={len(entries)}, action-log injection rows={len(action_entries)}")
        detail["injection_schedule"] = schedule
    is_slip = bool(report.get("inject_slip"))
    if not is_slip:
        for episode_id, sequence in injected.items():
            auditor.check(f"{name}:{episode_id}:clean_no_injection", not sequence,
                          f"clean condition has {len(sequence)} injected actions")
            detail = details.get(episode_id, {})
            action_injections = [r for r in detail.get("actions", [])
                                 if r.get("type") in {"pilot_action", "injected_action"}]
            auditor.check(f"{name}:{episode_id}:clean_action_log_no_injection", not action_injections,
                          f"clean actions.jsonl has {len(action_injections)} injection rows")
    else:
        for episode_id, sequence in injected.items():
            auditor.check(f"{name}:{episode_id}:ten_injected_actions", len(sequence) == 10,
                          f"expected 10 injected actions, got {len(sequence)}")
            detail = details.get(episode_id, {})
            action_injections = [r for r in detail.get("actions", [])
                                 if r.get("type") in {"pilot_action", "injected_action"}]
            auditor.check(f"{name}:{episode_id}:ten_action_log_injections", len(action_injections) == 10,
                          f"expected 10 pilot_action/injected_action rows, got {len(action_injections)}")
    mode = report.get("pilot_mode")
    for detail in details.values():
        decisions = [e.get("decision") for e in detail["pilot_events"] if e.get("type") == "checkpoint"]
        if mode == "oracle" and not is_slip:
            auditor.check(f"{name}:{detail['episode_id']}:oracle_clean_accept",
                          bool(decisions) and decisions[0] == "ACCEPT",
                          f"checkpoint decisions={decisions}")
        if mode == "oracle" and is_slip:
            auditor.check(f"{name}:{detail['episode_id']}:oracle_slip_revise_then_accept",
                          "REVISE" in decisions and "ACCEPT" in decisions[decisions.index("REVISE") + 1:]
                          if "REVISE" in decisions else False,
                          f"checkpoint decisions={decisions}")
    return ({"pilot_mode": mode, "inject_slip": is_slip,
             "episode_count": len(episodes),
             "success_count": sum(bool(ep.get("success")) for ep in episodes),
             "steps": [ep.get("steps") for ep in episodes],
             "interventions": [ep.get("interventions", 0) for ep in episodes],
             "timings_raw": {ep.get("episode_id"): {k: ep.get(k) for k in (
                 "latency_p50_s", "latency_p95_s", "sensor_to_command_p50_s",
                 "sensor_to_command_p95_s", "episode_wallclock_s")} for ep in episodes}}, details)


def run_audit(baseline_path: Path, pilot_path: Path, runs_root: Path) -> dict[str, Any]:
    auditor = Auditor(runs_root)
    baseline = None
    pilot = None
    for label, path in (("baseline_report", baseline_path), ("pilot_report", pilot_path)):
        if auditor.require_file(path, label):
            try:
                loaded = auditor.read_json(path)
                if label == "baseline_report":
                    baseline = loaded
                else:
                    pilot = loaded
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                auditor.check(label + ":parse", False, str(exc))
    baseline_summary = {}
    baseline_details: dict[str, dict[str, Any]] = {}
    if baseline is not None:
        episodes = baseline.get("episodes")
        auditor.check("baseline_episode_count", isinstance(episodes, list) and len(episodes) == 6,
                      f"expected six baseline episodes, got {len(episodes) if isinstance(episodes, list) else 'invalid'}")
        if isinstance(episodes, list):
            for episode in episodes:
                detail = auditor.audit_episode(baseline, episode, "baseline", pilot=False)
                if detail:
                    baseline_details[detail["episode_id"]] = detail
            baseline_summary = {"episode_count": len(episodes),
                                "success_count": sum(bool(ep.get("success")) for ep in episodes),
                                "steps": [ep.get("steps") for ep in episodes],
                                "timings_raw": {ep.get("episode_id"): {k: ep.get(k) for k in (
                                    "latency_p50_s", "latency_p95_s", "sensor_to_command_p50_s",
                                    "sensor_to_command_p95_s", "episode_wallclock_s")} for ep in episodes}}

    condition_summaries = {}
    condition_details: dict[str, dict[str, dict[str, Any]]] = {}
    if pilot is not None:
        conditions = pilot.get("conditions")
        if not isinstance(conditions, dict):
            auditor.check("pilot_conditions", False, "conditions map missing")
            conditions = {}
        auditor.check("pilot_required_conditions", REQUIRED_CONDITIONS.issubset(conditions),
                      f"missing: {sorted(REQUIRED_CONDITIONS - set(conditions))}")
        for name in sorted(REQUIRED_CONDITIONS & set(conditions)):
            summary, details = summarize_condition(auditor, name, conditions[name], runs_root)
            condition_summaries[name] = summary
            condition_details[name] = details
        for left, right in (("worker_only-slip", "oracle-slip"),):
            if left in conditions and right in conditions:
                left_details, right_details = condition_details.get(left, {}), condition_details.get(right, {})
                auditor.check("slip_arm_reset_sets", set(left_details) == set(right_details),
                              f"worker resets={sorted(left_details)}, oracle resets={sorted(right_details)}")
                for episode_id in sorted(set(left_details) & set(right_details)):
                    auditor.check(f"slip_arms_identical_schedule:{episode_id}",
                                  left_details[episode_id].get("injection_schedule") ==
                                  right_details[episode_id].get("injection_schedule"),
                                  "injected action values/order/step offsets/absolute physical steps differ across arms")

        # All four pilot arms must start from the same saved initial-state bytes per reset.
        hashes: dict[str, dict[str, str]] = {}
        for condition, report in conditions.items():
            if condition not in REQUIRED_CONDITIONS or not isinstance(report, dict):
                continue
            run_name = Path(str(report.get("artifact_path", "")).rstrip("/")).name
            for episode in report.get("episodes", []) if isinstance(report.get("episodes"), list) else []:
                episode_id = episode.get("episode_id")
                path = runs_root / run_name / "episodes" / str(episode_id) / "initial_state.npy"
                if auditor.require_file(path, f"{condition}:{episode_id}:initial_state_hash_input"):
                    hashes.setdefault(str(episode_id), {})[condition] = hashlib.sha256(path.read_bytes()).hexdigest()
        for episode_id, by_condition in hashes.items():
            auditor.check(f"matched_reset_initial_hash:{episode_id}",
                          set(by_condition) == REQUIRED_CONDITIONS and len(set(by_condition.values())) == 1,
                          f"condition hashes={by_condition}")
        expected_reset_ids = {ep.get("episode_id") for c in conditions.values()
                              if isinstance(c, dict) for ep in c.get("episodes", [])}
        auditor.check("matched_reset_hash_coverage", set(hashes) == expected_reset_ids
                      and all(set(hashes.get(e, {})) == REQUIRED_CONDITIONS for e in expected_reset_ids),
                      f"hashed={sorted(hashes)}, expected={sorted(str(x) for x in expected_reset_ids)}")

    return {"kind": "independent_policy_artifact_audit",
            "interpretation": "Descriptive evidence checks only; no significance or causal claim.",
            "baseline": baseline_summary,
            "pilot_conditions": condition_summaries,
            "checks": auditor.checks,
            "failure_count": len(auditor.issues),
            "failures": auditor.issues,
            "passed": not auditor.issues}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="artifacts/policy-six-episode-baseline.json")
    parser.add_argument("--pilot", default="artifacts/policy-pilot.json")
    parser.add_argument("--runs-root", default="artifacts/runs")
    parser.add_argument("--output", default="artifacts/evidence-audit.json")
    args = parser.parse_args(argv)
    result = run_audit(Path(args.baseline), Path(args.pilot), Path(args.runs_root))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "failure_count": result["failure_count"],
                      "output": str(output)}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
