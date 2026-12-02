import unittest

from sep.cup_goals import recovery_goal_id, revised_worker_instruction
from sep.goal_message_audit import audit_goal_messages


ORIGINAL = "Pick up the red coffee mug and place it on the wooden tray."
GOAL = "cup-to-tray-original-goal"


def applied_revision(revision=2, goal_id=None):
    return {"type": "executor_event", "kind": "goal_revised", "outcome": "applied",
            "goal_id": goal_id or recovery_goal_id(GOAL, revision),
            "subgoal_revision": revision}


def revised_update(revision=2, **overrides):
    row = {"type": "goal_instruction_update", "step": 100,
           "source_decision": "REVISE", "revision_goal_mode": "regrasp_then_finish_v1",
           "goal_id": recovery_goal_id(GOAL, revision), "subgoal_revision": revision,
           "prior_task_language": ORIGINAL,
           "task_language": revised_worker_instruction(ORIGINAL, "regrasp_then_finish_v1"),
           "ultimate_task_language": ORIGINAL, "authority": "goal_only"}
    row.update(overrides)
    return row


def query(instruction, goal=GOAL, revision=1):
    return {"type": "worker_query", "step": 101, "query_index": 2,
            "occluded": False, "task_language": instruction,
            "ultimate_task_language": ORIGINAL, "goal_id": goal,
            "subgoal_revision": revision}


class GoalMessageAuditTests(unittest.TestCase):
    def episode(self, mode="learned_checkpoint", revision_mode="regrasp_then_finish_v1",
                final=None, updates=1):
        return {"mode": mode, "revision_goal_mode": revision_mode,
                "ultimate_task_language": ORIGINAL,
                "final_worker_task_language": final or revised_worker_instruction(ORIGINAL, revision_mode),
                "goal_instruction_updates": updates}

    def test_valid_applied_revision_updates_instruction_before_new_query(self):
        trace = [applied_revision(), revised_update(),
                 query(revised_worker_instruction(ORIGINAL, "regrasp_then_finish_v1"),
                       recovery_goal_id(GOAL, 2), 2)]
        result = audit_goal_messages(self.episode(), trace)
        self.assertGreater(result["check_count"], 0)
        self.assertEqual(result["failures"], [])

    def test_update_without_applied_revise_is_rejected(self):
        result = audit_goal_messages(self.episode(), [revised_update(), query(ORIGINAL)])
        self.assertTrue(any("no preceding applied REVISE" in failure for failure in result["failures"]))

    def test_applied_revise_requires_update_before_any_worker_query(self):
        result = audit_goal_messages(self.episode(), [applied_revision(), query(ORIGINAL)])
        self.assertTrue(any("before required instruction update" in failure
                            for failure in result["failures"]))
        self.assertTrue(any("no matching goal instruction update" in failure
                            for failure in result["failures"]))

    def test_worker_only_cannot_have_applied_revise(self):
        ep = self.episode(mode="worker_only", updates=0)
        ep["final_worker_task_language"] = ORIGINAL
        result = audit_goal_messages(ep, [applied_revision()])
        self.assertTrue(any("worker_only trace" in failure for failure in result["failures"]))

    def test_wrong_cue_and_query_before_update_are_rejected(self):
        bad_update = revised_update(task_language=ORIGINAL + " Please do better.")
        trace = [query(revised_worker_instruction(ORIGINAL, "regrasp_then_finish_v1"),
                       recovery_goal_id(GOAL, 2), 2), applied_revision(), bad_update]
        result = audit_goal_messages(self.episode(), trace)
        self.assertTrue(any("instruction does not match active" in failure for failure in result["failures"]))
        self.assertTrue(any("exact recovery template" in failure for failure in result["failures"]))

    def test_worker_only_cannot_use_recovery_cue(self):
        ep = self.episode(mode="worker_only", updates=0)
        ep["final_worker_task_language"] = ORIGINAL
        trace = [query(revised_worker_instruction(ORIGINAL, "regrasp_then_finish_v1"), revision=0)]
        result = audit_goal_messages(ep, trace)
        self.assertTrue(any("worker query" in failure and "active instruction" in failure
                            for failure in result["failures"]))

    def test_legacy_report_without_update_fields_remains_compatible(self):
        self.assertEqual(audit_goal_messages({"success": False}, [{"type": "worker_query"}]),
                         {"check_count": 0, "failures": []})
        result = audit_goal_messages({"success": False}, [{"type": "goal_instruction_update"}])
        self.assertTrue(result["failures"])

    def test_update_rejects_evaluator_or_geometry_fields(self):
        row = revised_update(evaluator_cup_position=[0, 0, 0])
        result = audit_goal_messages(self.episode(), [applied_revision(), row])
        self.assertTrue(any("non-message or evaluator fields" in failure for failure in result["failures"]))


if __name__ == "__main__":
    unittest.main()
