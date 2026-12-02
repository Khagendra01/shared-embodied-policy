import unittest

from sep.actor_history import (ACTOR_HISTORY_VERSION, history_indices,
                               history_prompt, validate_actor_history)


def fixture_history(offset=8):
    return {
        "version": ACTOR_HISTORY_VERSION,
        "physical_steps_ago": offset,
        "image_path": "/private/episode/0001-image_path.png",
        "wrist_image_path": "/private/episode/0001-wrist_image_path.png",
        "proprio": [float(i) for i in range(8)],
        "recent_controller_actions": [[i / 10] * 7 for i in range(offset)],
    }


class ActorHistoryTests(unittest.TestCase):
    def test_history_window_is_causal_and_current_action_is_excluded(self):
        self.assertEqual(history_indices(0), (0, []))
        self.assertEqual(history_indices(3), (0, [0, 1, 2]))
        self.assertEqual(history_indices(9), (1, list(range(1, 9))))
        self.assertEqual(history_indices(30), (22, list(range(22, 30))) )

    def test_prompt_uses_declared_context_and_never_exposes_paths(self):
        history = fixture_history()
        prompt = history_prompt("Move the mug.", history)
        self.assertIn("current external, current wrist, prior external, prior wrist", prompt)
        self.assertIn("8 physical steps before current", prompt)
        self.assertIn("Executed controller commands since that observation, oldest first", prompt)
        self.assertNotIn("/private/episode", prompt)
        self.assertNotIn("evaluator", prompt.lower())

    def test_rejects_future_offsets_mismatched_history_and_extra_fields(self):
        bad = fixture_history(1)
        bad["physical_steps_ago"] = 9
        with self.assertRaisesRegex(ValueError, "physical_steps_ago"):
            validate_actor_history(bad)
        bad = fixture_history(2)
        bad["recent_controller_actions"].pop()
        with self.assertRaisesRegex(ValueError, "action count"):
            validate_actor_history(bad)
        bad = fixture_history(0)
        bad["phase"] = "recoverable_slip"
        with self.assertRaisesRegex(ValueError, "allowlisted"):
            history_prompt("Move the mug.", bad)

    def test_rejects_malformed_proprio_and_action_vectors(self):
        bad = fixture_history(0)
        bad["proprio"] = [0] * 7
        with self.assertRaisesRegex(ValueError, "proprio"):
            validate_actor_history(bad)
        bad = fixture_history(1)
        bad["recent_controller_actions"][0][-1] = 1.1
        with self.assertRaisesRegex(ValueError, "controller action"):
            validate_actor_history(bad)


if __name__ == "__main__":
    unittest.main()
