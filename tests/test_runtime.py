import json
from datetime import datetime, timedelta, timezone
import unittest

from sep.runtime import CheckpointExecutor, Decision, Evidence, ExecutionState, demo_episode


class Clock:
    def __init__(self):
        self.value = datetime(2025, 1, 1, tzinfo=timezone.utc)

    def __call__(self):
        return self.value


class CheckpointExecutorTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.executor = CheckpointExecutor("goal-a", clock=self.clock)
        self.executor.request_checkpoint("cp-1")

    def evidence(self, id, offset=1):
        return Evidence(id, self.clock.value + timedelta(seconds=offset), "proof")

    def decide(self, choice, checkpoint="cp-1", revision=1, evidence=()):
        return self.executor.decide(choice, checkpoint_id=checkpoint,
                                    revision=revision, evidence=evidence)

    def test_wait_does_not_unblock(self):
        self.decide(Decision.WAIT)
        self.assertEqual(self.executor.state, ExecutionState.BLOCKED)
        self.assertFalse(self.executor.worker_may_run)

    def test_stale_accept_is_logged_and_ignored(self):
        event = self.decide(Decision.ACCEPT, revision=0,
                            evidence=[Evidence("e1", self.clock.value, "old revision")])
        self.assertEqual(event.note, "stale decision ignored")
        self.assertEqual(self.executor.state, ExecutionState.BLOCKED)

    def test_accept_needs_fresh_evidence(self):
        before = Evidence("old", self.clock.value, "predates request")
        event = self.decide(Decision.ACCEPT, evidence=[before])
        self.assertEqual(event.decision, Decision.VERIFY.value)
        self.assertEqual(self.executor.state, ExecutionState.BLOCKED)
        self.clock.value += timedelta(seconds=1)
        self.decide(Decision.ACCEPT, evidence=[self.evidence("new", 0)])
        self.assertEqual(self.executor.state, ExecutionState.RUNNING)
        self.assertTrue(self.executor.worker_may_run)

    def test_timeout_stays_blocked_and_requests_evidence(self):
        self.clock.value += timedelta(seconds=20)
        event = self.executor.check_timeout(timedelta(seconds=10))
        self.assertEqual(event.decision, Decision.VERIFY.value)
        self.assertIn("fresh evidence requested", event.note)
        self.assertEqual(self.executor.state, ExecutionState.BLOCKED)

    def test_timeout_requires_evidence_newer_than_timeout(self):
        self.clock.value += timedelta(seconds=20)
        self.executor.check_timeout(timedelta(seconds=10))
        old = Evidence("before-timeout", self.clock.value - timedelta(seconds=1), "too old")
        event = self.decide(Decision.ACCEPT, evidence=[old])
        self.assertEqual(event.outcome, "ignored")
        self.assertEqual(self.executor.state, ExecutionState.BLOCKED)
        self.clock.value += timedelta(seconds=1)
        self.decide(Decision.ACCEPT, evidence=[self.evidence("after-timeout", 0)])
        self.assertEqual(self.executor.state, ExecutionState.RUNNING)

    def test_future_evidence_is_rejected(self):
        with self.assertRaises(ValueError):
            self.decide(Decision.ACCEPT, evidence=[self.evidence("future", 1)])

    def test_stale_revise_does_not_change_state(self):
        event = self.decide(Decision.REVISE, revision=0)
        self.assertEqual(event.outcome, "ignored")
        self.assertEqual(self.executor.state, ExecutionState.BLOCKED)
        self.assertEqual(self.executor.revision, 1)

    def test_matching_revise_renames_goal_in_single_revision(self):
        event = self.executor.decide(
            Decision.REVISE, checkpoint_id="cp-1", revision=1,
            revised_goal_id="goal-a#revision-2",
        )
        self.assertEqual(event.outcome, "applied")
        self.assertEqual(event.goal_id, "goal-a#revision-2")
        self.assertEqual(event.subgoal_revision, 2)
        self.assertEqual(self.executor.revision, 2)
        self.assertEqual(self.executor.goal_id, "goal-a#revision-2")
        self.assertEqual(self.executor.state, ExecutionState.READY)
        self.assertIsNone(self.executor.checkpoint_id)
        self.assertEqual(sum(e.kind == "goal_revised" for e in self.executor.events), 1)

    def test_stale_revise_cannot_rename_goal_or_change_authority(self):
        event = self.executor.decide(
            Decision.REVISE, checkpoint_id="cp-1", revision=0,
            revised_goal_id="attacker-selected-goal",
        )
        self.assertEqual(event.outcome, "ignored")
        self.assertEqual(self.executor.goal_id, "goal-a")
        self.assertEqual(self.executor.revision, 1)
        self.assertEqual(self.executor.state, ExecutionState.BLOCKED)
        self.assertEqual(self.executor.checkpoint_id, "cp-1")

    def test_non_revise_cannot_supply_goal_id(self):
        with self.assertRaises(ValueError):
            self.executor.decide(
                Decision.WAIT, checkpoint_id="cp-1", revision=1,
                revised_goal_id="renamed",
            )
        self.assertEqual(self.executor.goal_id, "goal-a")
        self.assertEqual(self.executor.revision, 1)

    def test_blocked_checkpoint_cannot_be_replaced(self):
        with self.assertRaises(RuntimeError):
            self.executor.request_checkpoint("cp-2", blocking=False)
        self.assertEqual(self.executor.checkpoint_id, "cp-1")

    def test_completed_executor_ignores_decisions_until_explicit_revision(self):
        self.clock.value += timedelta(seconds=1)
        self.decide(Decision.ACCEPT, evidence=[self.evidence("review", 0)])
        completed = self.executor.complete(evidence=[self.evidence("done", 0)])
        self.assertEqual(completed.kind, "goal_completion")
        self.assertEqual(completed.outcome, "completed")
        ignored = self.executor.decide(Decision.REVISE, checkpoint_id="cp-1", revision=1)
        self.assertEqual(ignored.outcome, "ignored")
        self.assertEqual(self.executor.state, ExecutionState.COMPLETE)
        self.executor.revise_goal()
        self.assertEqual(self.executor.state, ExecutionState.READY)

    def test_revision_invalidates_prior_checkpoint_and_accept(self):
        self.executor.revise_goal()
        self.assertEqual(self.executor.state, ExecutionState.READY)
        self.assertIsNone(self.executor.checkpoint_id)
        event = self.decide(Decision.ACCEPT, revision=1,
                            evidence=[Evidence("e", self.clock.value, "old revision")])
        self.assertEqual(event.note, "stale decision ignored")
        self.assertEqual(event.outcome, "ignored")
        self.assertEqual(self.executor.state, ExecutionState.READY)

    def test_completion_is_separate_from_checkpoint_acceptance(self):
        self.clock.value += timedelta(seconds=1)
        self.decide(Decision.ACCEPT, evidence=[self.evidence("review", 0)])
        self.assertEqual(self.executor.state, ExecutionState.RUNNING)
        self.clock.value += timedelta(seconds=1)
        self.executor.complete(evidence=[self.evidence("done", 0)])
        self.assertEqual(self.executor.state, ExecutionState.COMPLETE)
        with self.assertRaises(RuntimeError):
            self.executor.request_checkpoint("later")

    def test_jsonl_is_serializable(self):
        self.executor.to_jsonl()
        rows = [json.loads(line) for line in self.executor.to_jsonl().splitlines()]
        self.assertEqual(rows[-1]["checkpoint_id"], "cp-1")
        self.assertEqual(rows[-1]["state"], "BLOCKED")

    def test_demo_covers_stale_timeout_and_fresh_accept(self):
        events = demo_episode()
        notes = [event["note"] for event in events]
        self.assertTrue(any("stale decision ignored" in note for note in notes))
        self.assertTrue(any("timed out" in note for note in notes))
        self.assertEqual(events[-1]["decision"], "ACCEPT")
        self.assertEqual(events[-1]["state"], "RUNNING")
        self.assertEqual(events[-1]["outcome"], "accepted")


if __name__ == "__main__":
    unittest.main()
