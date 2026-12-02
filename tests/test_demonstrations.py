import unittest
from sep.demonstrations import cup_normalization, expert_chunk_eligible, normalize_controller_action, denormalize_controller_action, chunk_actions, family_split


class DemonstrationConversionTests(unittest.TestCase):
    def setUp(self):
        self.stats = {"q01": [-1] * 6 + [0], "q99": [1] * 7,
                      "mask": [True] * 6 + [False]}

    def test_gripper_convention_and_roundtrip(self):
        for gripper in (-1, 1):
            action = [0.2, -0.3, 0.1, 0, 0, 0, gripper]
            target = normalize_controller_action(action, self.stats)
            self.assertEqual(target[-1], 1 if gripper == -1 else 0)
            for a, b in zip(denormalize_controller_action(target, self.stats), action):
                self.assertAlmostEqual(a, b)

    def test_saved_mask_and_quantile_clipping(self):
        action = [4, -4, 0, 0, 0, 0, -1]
        self.assertEqual(normalize_controller_action(action, self.stats), [1, -1, 0, 0, 0, 0, 1])
        with self.assertRaises(ValueError):
            normalize_controller_action([float('nan')] * 7, self.stats)

    def test_terminal_padding_is_declared(self):
        chunk, valid = chunk_actions([[0] * 7, [1] * 7], 1)
        self.assertEqual(valid, 1)
        self.assertEqual(len(chunk), 8)
        self.assertTrue(all(a == [1] * 7 for a in chunk))

    def test_scene_family_assignment_is_stable(self):
        self.assertEqual(family_split("camera-family-1"), family_split("camera-family-1"))
        self.assertEqual({family_split(f"family-{i}") for i in range(100)}, {"train", "dev", "test"})

    def test_cup_bounds_preserve_large_wrist_commands(self):
        stats = cup_normalization()["action"]
        command = [.85, -.85, .85, -.85, .85, -.85, 1.]
        target = normalize_controller_action(command, stats)
        for expected, actual in zip(command, denormalize_controller_action(target, stats)):
            self.assertAlmostEqual(expected, actual)

    def test_worker_starts_after_external_settling_and_excludes_faults(self):
        rows = ([{"phase": "initial_settle", "action_source": "expert"} for _ in range(30)] +
                [{"phase": "approach", "action_source": "expert"} for _ in range(24)])
        selected = [i for i in range(len(rows)) if expert_chunk_eligible(rows, i, 30)]
        self.assertEqual(selected, [30, 38, 46])
        rows[40]["action_source"] = "intervention"
        self.assertEqual([i for i in range(len(rows)) if expert_chunk_eligible(rows, i, 30)], [30, 46])
