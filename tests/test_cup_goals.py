import unittest

from sep.cup_goals import recovery_goal_id, revised_worker_instruction


class CupGoalHelpersTests(unittest.TestCase):
    def test_original_mode_preserves_instruction_verbatim(self):
        original = "Place the mug on the tray.  "
        self.assertEqual(revised_worker_instruction(original), original)
        self.assertEqual(revised_worker_instruction(original, "original_task"), original)

    def test_recovery_mode_appends_fixed_cue_without_replacing_task(self):
        original = "Place the mug on the wooden tray."
        result = revised_worker_instruction(original, "regrasp_then_finish_v1")
        self.assertTrue(result.startswith(original + " "))
        self.assertEqual(
            result[len(original) + 1:],
            "If the mug is not securely grasped, regrasp and lift it; then finish placing it on the wooden tray.",
        )

    def test_instruction_arguments_are_validated(self):
        for task, mode in (("", "original_task"), ("task", "unknown"), (None, "original_task")):
            with self.subTest(task=task, mode=mode), self.assertRaises(ValueError):
                revised_worker_instruction(task, mode)

    def test_recovery_goal_id_keeps_parent_and_marks_revision(self):
        self.assertEqual(recovery_goal_id("cup-placement", 2), "cup-placement#revision-2")

    def test_recovery_goal_id_rejects_invalid_values(self):
        for goal, revision in (("", 1), ("goal", 0), ("goal", -1), ("goal", True), ("goal", "2")):
            with self.subTest(goal=goal, revision=revision), self.assertRaises(ValueError):
                recovery_goal_id(goal, revision)


if __name__ == "__main__":
    unittest.main()
