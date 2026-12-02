import unittest
import json
import tempfile
from pathlib import Path

from sep.checkpoint_audit import (accepted_checkpoint_has_fresh_evidence,
                                  audit_checkpoint_matrix, physical_actions)


FOUR_MODES = {"worker_only", "learned_checkpoint", "oracle_checkpoint", "scripted_visual"}
FIVE_MODES = FOUR_MODES | {"single_context"}
CONDITIONS = ("clean", "recoverable_slip", "ambiguous")


def write_matrix(directory, *, modes=FOUR_MODES, altered_prefix=None, duplicate=False, missing=False,
                 single_prefix_mismatch=False, joint_decision="ACCEPT"):
    episodes = []
    for mode in sorted(modes):
        for condition in CONDITIONS:
            action = [0, 0, 0, 0, 0, 0, 0]
            if condition == "recoverable_slip":
                action[-1] = -1
                phases = ["recoverable_slip_open"] * 6 + ["recoverable_slip_settle"] * 8
            else:
                phases = ["worker"]
            if altered_prefix == mode and condition == "clean":
                action[0] = .5
            trace = [{"type": "physical_transition", "step": index, "phase": phase,
                      "executed_action": action if condition == "recoverable_slip" else
                      ([.5, 0, 0, 0, 0, 0, 0] if altered_prefix == mode and condition == "clean" else [0]*7)}
                     for index, phase in enumerate(phases, 1)]
            episode = {"mode": mode, "condition": condition, "trace_path": f"{mode}-{condition}.jsonl",
                "physical_steps": len(trace), "initial_actor_proprio_sha256": "same",
                "first_trigger_physical_step": 1, "success": False, "status": "failed"}
            if condition == "recoverable_slip":
                episode["fault_evaluator_labels"] = {"held_before": True, "held_after": False, "fault_valid": True}
            if mode == "single_context" and joint_decision is not None:
                candidate = [[0.0] * 7 for _ in range(8)]
                trace.append({"type": "joint_checkpoint_query", "step": 1, "subgoal_revision": 1,
                    "decision": joint_decision, "transformer_forward_calls": 1,
                    "motor_chunk_retained": joint_decision == "ACCEPT",
                    "normalized_candidate": candidate})
                trace.append({"type": "worker_query", "step": 1, "subgoal_revision": 1,
                    "from_joint_checkpoint_forward": True, "executor_state": "RUNNING"})
                if single_prefix_mismatch and condition == "clean":
                    trace.append({"type": "worker_query", "step": 2, "subgoal_revision": 1,
                        "from_joint_checkpoint_forward": True, "executor_state": "RUNNING"})
                episode["supervisor_queries"] = 1
            trace_name = f"{mode}-{condition}.jsonl"
            (directory / trace_name).write_text("".join(json.dumps(row)+"\n" for row in trace))
            episode["trace_path"] = trace_name
            episodes.append(episode)
    if missing:
        episodes = [e for e in episodes if not (e["mode"] == "scripted_visual" and e["condition"] == "ambiguous")]
    if duplicate:
        episodes.append(dict(episodes[0]))
    report_path = directory / "matrix.json"
    report_path.write_text(json.dumps({"artifact_path": str(directory), "episodes": episodes}))
    return report_path


class CheckpointAuditTests(unittest.TestCase):
    def test_acceptance_requires_evidence_strictly_after_request(self):
        request = "2026-01-01T00:00:00+00:00"
        decision = "2026-01-01T00:00:02+00:00"
        evidence = [{"observed_at": "2026-01-01T00:00:01+00:00"}]
        self.assertTrue(accepted_checkpoint_has_fresh_evidence(request, decision, evidence))

    def test_rejects_stale_or_future_evidence(self):
        request = "2026-01-01T00:00:00+00:00"
        decision = "2026-01-01T00:00:02+00:00"
        self.assertFalse(accepted_checkpoint_has_fresh_evidence(
            request, decision, [{"observed_at": request}]))
        self.assertFalse(accepted_checkpoint_has_fresh_evidence(
            request, decision, [{"observed_at": "2026-01-01T00:00:03+00:00"}]))

    def test_terminal_steps_are_converted_from_pre_action_to_one_based(self):
        trace = [
            {"type": "physical_transition", "step": 1, "executed_action": [0] * 7},
            {"type": "terminal_verification", "step": 1, "executed_action": [1] * 7},
        ]
        self.assertEqual(physical_actions(trace), {1: [0] * 7, 2: [1] * 7})

    def test_valid_four_arm_matrix_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = write_matrix(Path(temp))
            result = audit_checkpoint_matrix(path, expected_modes=FOUR_MODES)
        self.assertTrue(result["passed"], result["failures"])

    def test_four_arm_matrix_rejects_duplicate_and_missing_condition(self):
        for options in ({"duplicate": True}, {"missing": True}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as temp:
                path = write_matrix(Path(temp), **options)
                result = audit_checkpoint_matrix(path, expected_modes=FOUR_MODES)
                self.assertFalse(result["passed"])
                self.assertTrue(any("matrix is incomplete or duplicated" in failure
                                    for failure in result["failures"]))

    def test_fourth_mode_prefix_mismatch_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = write_matrix(Path(temp), altered_prefix="scripted_visual")
            result = audit_checkpoint_matrix(path, expected_modes=FOUR_MODES)
        self.assertFalse(result["passed"])
        self.assertTrue(any("executed action prefix" in failure for failure in result["failures"]))

    def test_valid_five_arm_matrix_with_single_context_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = write_matrix(Path(temp), modes=FIVE_MODES, joint_decision=None)
            result = audit_checkpoint_matrix(path, expected_modes=FIVE_MODES)
        self.assertTrue(result["passed"], result["failures"])

    def test_fifth_mode_prefix_mismatch_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = write_matrix(Path(temp), modes=FIVE_MODES, altered_prefix="single_context")
            result = audit_checkpoint_matrix(path, expected_modes=FIVE_MODES)
        self.assertFalse(result["passed"])
        self.assertTrue(any("executed action prefix" in failure for failure in result["failures"]))

    def test_joint_query_requires_single_forward_candidate_and_acceptance_before_worker(self):
        for bad_decision in ("REVISE", "WAIT", "VERIFY"):
            with self.subTest(decision=bad_decision), tempfile.TemporaryDirectory() as temp:
                path = write_matrix(Path(temp), modes=FIVE_MODES, joint_decision=bad_decision)
                result = audit_checkpoint_matrix(path, expected_modes=FIVE_MODES)
                self.assertFalse(result["passed"])
                self.assertTrue(any("lacks a preceding ACCEPT" in failure
                                    for failure in result["failures"]))

    def test_joint_admission_uses_preceding_executor_events(self):
        for admitted in (True, False):
            with self.subTest(admitted=admitted), tempfile.TemporaryDirectory() as temp:
                path = write_matrix(Path(temp), modes=FIVE_MODES)
                trace_path = Path(temp) / "single_context-clean.jsonl"
                rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
                worker_index = next(i for i, row in enumerate(rows) if row.get("type") == "worker_query")
                if admitted:
                    rows[worker_index].pop("executor_state")
                rows.insert(worker_index, {"type": "executor_event", "state": "READY" if admitted else "BLOCKED"})
                rows.append({"type": "executor_event", "state": "COMPLETE"})
                trace_path.write_text("".join(json.dumps(row)+"\n" for row in rows))
                result = audit_checkpoint_matrix(path, expected_modes=FIVE_MODES)
                self.assertEqual(result["passed"], admitted)

    def test_joint_query_audits_forward_count_candidate_retention_and_executor_admission(self):
        mutations = [
            ("transformer_forward_calls", 2, "exactly one transformer forward"),
            ("motor_chunk_retained", False, "retention disagrees"),
            ("normalized_candidate", [[float("nan")] * 7 for _ in range(8)], "not finite 8x7"),
        ]
        for field, value, expected in mutations:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                path = write_matrix(Path(temp), modes=FIVE_MODES)
                trace_path = Path(temp) / "single_context-clean.jsonl"
                rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
                joint = next(row for row in rows if row.get("type") == "joint_checkpoint_query")
                joint[field] = value
                trace_path.write_text("".join(json.dumps(row)+"\n" for row in rows))
                result = audit_checkpoint_matrix(path, expected_modes=FIVE_MODES)
                self.assertTrue(any(expected in failure for failure in result["failures"]))
        with tempfile.TemporaryDirectory() as temp:
            path = write_matrix(Path(temp), modes=FIVE_MODES)
            trace_path = Path(temp) / "single_context-clean.jsonl"
            rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
            worker = next(row for row in rows if row.get("type") == "worker_query")
            worker["executor_state"] = "BLOCKED"
            trace_path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            result = audit_checkpoint_matrix(path, expected_modes=FIVE_MODES)
            self.assertTrue(any("without an admitted executor state" in failure
                                for failure in result["failures"]))
        with tempfile.TemporaryDirectory() as temp:
            path = write_matrix(Path(temp), modes=FIVE_MODES)
            report = json.loads(path.read_text())
            episode = next(row for row in report["episodes"]
                           if row["mode"] == "single_context" and row["condition"] == "clean")
            episode["supervisor_queries"] = 2
            path.write_text(json.dumps(report))
            result = audit_checkpoint_matrix(path, expected_modes=FIVE_MODES)
            self.assertTrue(any("supervisor_queries disagrees" in failure
                                for failure in result["failures"]))


if __name__ == "__main__":
    unittest.main()
