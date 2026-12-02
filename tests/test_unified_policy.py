import unittest
from types import SimpleNamespace

from sep.supervisor_probe import _probe_filename, _validate_decoder_mode
from sep.unified_policy import _joint_forward, predict_unified


class UnifiedPolicyTests(unittest.TestCase):
    def test_decoder_mode_is_explicit_and_maps_to_distinct_artifacts(self):
        self.assertEqual(_validate_decoder_mode("separate"), "separate")
        self.assertEqual(_validate_decoder_mode("unified"), "unified")
        self.assertEqual(_probe_filename("separate"), "supervisor_probe.pt")
        self.assertEqual(_probe_filename("unified"), "unified_probe.pt")
        with self.assertRaisesRegex(ValueError, "decoder_mode"):
            _probe_filename("joint")

    def test_joint_forward_rejects_unknown_event_without_runtime_imports(self):
        with self.assertRaisesRegex(ValueError, "event_type"):
            _joint_forward(None, None, None, "move", event_type="unknown")

    def test_prediction_requires_a_fitted_unified_head(self):
        with self.assertRaisesRegex(ValueError, "fitted unified_probe"):
            predict_unified(SimpleNamespace(unified_probe=None), None, [0] * 8, "move")


if __name__ == "__main__":
    unittest.main()
