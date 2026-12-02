"""Lightweight data weighting and frozen-artifact safeguards."""
from pathlib import Path
import tempfile
import unittest

from sep.supervisor_probe import _component_hashes, _group_metrics, _source_balanced_weights


class SupervisorProbeContractTests(unittest.TestCase):
    def test_source_weights_balance_classes_then_sources(self):
        rows = [{"decision": "ACCEPT", "source": "a"},
                {"decision": "ACCEPT", "source": "a"},
                {"decision": "ACCEPT", "source": "b"},
                {"decision": "WAIT", "source": "a"}]
        weights = _source_balanced_weights(rows)
        self.assertAlmostEqual(sum(weights[:3]), .5)
        self.assertAlmostEqual(weights[0] + weights[1], .25)
        self.assertAlmostEqual(weights[2], .25)
        self.assertAlmostEqual(weights[3], .5)
        self.assertAlmostEqual(sum(weights), 1.)

    def test_missing_sources_share_the_expert_group(self):
        weights = _source_balanced_weights([
            {"decision": "WAIT"}, {"decision": "WAIT", "source": "expert_collection"},
            {"decision": "WAIT", "source": "replay"}])
        self.assertEqual(weights, [.25, .25, .5])

    def test_source_weights_reject_empty_training_data(self):
        with self.assertRaises(ValueError):
            _source_balanced_weights([])

    def test_metrics_do_not_hide_missing_classes(self):
        metrics = _group_metrics([{"actual": "ACCEPT", "predicted": "VERIFY"},
                                  {"actual": "VERIFY", "predicted": "VERIFY"}])
        self.assertEqual(metrics["accuracy"], .5)
        self.assertEqual(metrics["class_accuracy"]["ACCEPT"], 0.)
        self.assertIsNone(metrics["class_accuracy"]["REVISE"])
        self.assertEqual(metrics["confusion"]["ACCEPT"], {"VERIFY": 1})
        self.assertIsNone(_group_metrics([])["accuracy"])

    def test_frozen_component_hashes_detect_worker_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "shared_adapter").mkdir()
            (root / "shared_adapter" / "weights.bin").write_bytes(b"adapter")
            for name in ("action_head.pt", "proprio_projector.pt", "normalization.json"):
                (root / name).write_bytes(name.encode())
            before = _component_hashes(root)
            (root / "supervisor_probe.pt").write_bytes(b"new probe")
            self.assertEqual(before, _component_hashes(root))
            (root / "action_head.pt").write_bytes(b"changed worker")
            self.assertNotEqual(before, _component_hashes(root))

    def test_missing_frozen_artifacts_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                _component_hashes(Path(folder))


if __name__ == "__main__":
    unittest.main()
