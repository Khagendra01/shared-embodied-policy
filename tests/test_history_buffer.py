"""stdlib contracts for causal, bounded actor history."""
import unittest

from sep.history_buffer import ActorHistoryBuffer


def observation(step, primary=None, wrist=None):
    return (primary if primary is not None else object(),
            wrist if wrist is not None else object(), [float(step)] * 8)


class ActorHistoryBufferTests(unittest.TestCase):
    def test_window_is_fixed_at_eight(self):
        with self.assertRaisesRegex(ValueError, "window=8 only"):
            ActorHistoryBuffer(window=4)
        with self.assertRaisesRegex(ValueError, "window=8 only"):
            ActorHistoryBuffer(window=True)

    def test_first_snapshot_uses_earliest_available_frame(self):
        history = ActorHistoryBuffer()
        primary, wrist, proprio = observation(0)
        history.record(0, primary, wrist, proprio)
        result = history.snapshot(0)
        self.assertEqual(result["version"], "actor_window8_v1")
        self.assertEqual(result["physical_steps_ago"], 0)
        self.assertIs(result["_raw_images"][0], primary)
        self.assertIs(result["_raw_images"][1], wrist)
        self.assertEqual(result["proprio"], tuple(proprio))

    def test_current_action_never_enters_its_own_snapshot(self):
        history = ActorHistoryBuffer()
        history.record(0, *observation(0))
        history.record_action(0, [0.5] * 7)
        self.assertEqual(history.snapshot(0)["recent_controller_actions"], [])
        history.record(1, *observation(1))
        self.assertEqual(history.snapshot(1)["recent_controller_actions"], [(0.5,) * 7])

    def test_fixed_eight_step_sensor_and_action_window(self):
        history = ActorHistoryBuffer()
        for step in range(30):
            history.record(step, *observation(step))
            if step < 29:
                history.record_action(step, [step / 30] * 7)
        current = history.snapshot(29)
        self.assertEqual(current["physical_steps_ago"], 8)
        self.assertEqual(current["proprio"], (21.0,) * 8)
        self.assertEqual(len(current["recent_controller_actions"]), 8)
        self.assertEqual(current["recent_controller_actions"], [(i / 30,) * 7 for i in range(21, 29)])

    def test_same_step_refresh_replaces_both_actor_images(self):
        history = ActorHistoryBuffer()
        history.record(0, *observation(0))
        refreshed_primary, refreshed_wrist = object(), object()
        history.record(0, refreshed_primary, refreshed_wrist, [9] * 8)
        snapshot = history.snapshot(0)
        self.assertIs(snapshot["_raw_images"][0], refreshed_primary)
        self.assertIs(snapshot["_raw_images"][1], refreshed_wrist)
        self.assertEqual(snapshot["proprio"], (9.0,) * 8)

    def test_current_command_does_not_evict_oldest_past_command(self):
        history = ActorHistoryBuffer()
        for step in range(12):
            history.record(step, *observation(step))
            history.record_action(step, [step / 20] * 7)
        snapshot = history.snapshot(11)
        self.assertEqual(snapshot["recent_controller_actions"],
                         [(step / 20,) * 7 for step in range(3, 11)])
        self.assertEqual(snapshot["physical_steps_ago"], 8)

    def test_rejects_future_skipped_or_reversed_steps(self):
        history = ActorHistoryBuffer()
        with self.assertRaises(ValueError):
            history.record(1, *observation(1))
        history.record(0, *observation(0))
        with self.assertRaises(ValueError):
            history.record(2, *observation(2))
        history.record(1, *observation(1))
        with self.assertRaises(ValueError):
            history.record(0, *observation(0))
        with self.assertRaises(ValueError):
            history.snapshot(2)

    def test_rejects_invalid_proprio_and_action(self):
        history = ActorHistoryBuffer()
        with self.assertRaisesRegex(ValueError, "proprio"):
            history.record(0, object(), object(), [0] * 7)
        with self.assertRaisesRegex(ValueError, "proprio"):
            history.record(0, object(), object(), [0] * 7 + [float("nan")])
        history.record(0, *observation(0))
        for bad_action in ([0] * 6, [0] * 6 + [float("inf")], [0] * 6 + [1.1]):
            with self.subTest(action=bad_action), self.assertRaises(ValueError):
                history.record_action(0, bad_action)
        history.record_action(0, [0.0] * 7)
        with self.assertRaisesRegex(ValueError, "already recorded"):
            history.record_action(0, [0.0] * 7)

    def test_api_has_no_ground_truth_or_arbitrary_record_input(self):
        history = ActorHistoryBuffer()
        with self.assertRaises(TypeError):
            history.record(0, object(), object(), [0] * 8, target=[0])
        history.record(0, *observation(0))
        with self.assertRaises(TypeError):
            history.record_action(0, [0] * 7, evaluator_label=[0])
        self.assertEqual(set(history.snapshot(0)), {
            "version", "physical_steps_ago", "proprio",
            "recent_controller_actions", "_raw_images"})


if __name__ == "__main__":
    unittest.main()
