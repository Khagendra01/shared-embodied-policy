import unittest

from sep.checkpoint_replay import (declared_history_steps, physical_actions,
                                   select_capture_events, select_pilot_episodes)


class CheckpointReplaySelectionTests(unittest.TestCase):
    def test_history_contract_accepts_only_matching_zero_or_eight(self):
        self.assertEqual(declared_history_steps({"actor_history_steps": 0, "episodes": []}, {}), 0)
        report = {"episodes": [{"actor_history_steps": 8}]}
        self.assertEqual(declared_history_steps(report, {"actor_history_steps": 8}), 8)
        # Expert collection manifests declare this same contract as history_steps.
        self.assertEqual(declared_history_steps(report, {"history_steps": 8, "num_images": 4}), 8)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            declared_history_steps(report, {"history_steps": 0})
        with self.assertRaisesRegex(ValueError, "0 or 8"):
            declared_history_steps({"episodes": [{"actor_history_steps": 4}]}, {})
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            declared_history_steps({"episodes": [{"actor_history_steps": 8},
                                                  {"actor_history_steps": 0}]}, {})

    def test_history_metadata_aliases_are_validated_without_coercion(self):
        report = {"episodes": [{"actor_history_steps": 8}]}
        for malformed in (True, "8", 4):
            with self.subTest(malformed=malformed), self.assertRaisesRegex(ValueError, "0 or 8"):
                declared_history_steps(report, {"history_steps": malformed})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            declared_history_steps(report, {"actor_history_steps": 8, "history_steps": 0})

    def test_only_requested_worker_only_modes_keep_original_split(self):
        report = {"episodes": [
            {"mode": "worker_only", "family": "train", "seed": 0},
            {"mode": "learned_checkpoint", "family": "train", "seed": 0},
            {"mode": "worker_only", "family": "dev", "seed": 1},
            {"mode": "worker_only", "family": "test", "seed": 2},
        ]}
        selected = select_pilot_episodes(report)
        self.assertEqual([row["family"] for row in selected], ["train", "dev", "test"])
        selected_all_splits = select_pilot_episodes(report, modes=("worker_only", "learned_checkpoint"))
        self.assertEqual([row["family"] for row in selected_all_splits], ["train", "dev", "test"])

    def test_capture_events_keep_post_settle_replans_and_masked_queries_in_order(self):
        trace = [
            {"type": "worker_query", "step": 30, "occluded": True},
            {"type": "worker_query", "step": 31, "occluded": False},
            {"type": "worker_replan", "step": 32, "occluded": False},
            {"type": "worker_query", "step": 33, "occluded": True},
            {"type": "physical_transition", "step": 34},
        ]
        selected = select_capture_events(trace)
        self.assertEqual([index for index, _ in selected], [2, 3])
        self.assertEqual([event["type"] for _, event in selected], ["worker_replan", "worker_query"])

    def test_physical_action_extraction_preserves_order_and_terminal_settling(self):
        trace = [
            {"type": "physical_transition", "step": 1, "executed_action": [0] * 7},
            {"type": "worker_query", "step": 1},
            {"type": "physical_transition", "step": 2, "executed_action": [1] * 7},
            {"type": "terminal_verification", "step": 2, "executed_action": [-1] * 7},
        ]
        actions = physical_actions(trace)
        self.assertEqual([event["executed_action"][0] for event in actions], [0, 1, -1])


if __name__ == "__main__":
    unittest.main()
