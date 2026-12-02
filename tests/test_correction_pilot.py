import unittest

from sep.correction_pilot import post_fault_prefix


class CorrectionPrefixTests(unittest.TestCase):
    def trace(self):
        return [
            {"type": "physical_transition", "step": 1, "executed_action": [0.] * 7},
            {"type": "physical_transition", "step": 2, "executed_action": [0.] * 7},
            {"type": "physical_fault_injection", "step": 2, "fault_valid": True,
             "teleport": False, "held_before": True, "held_after": False},
            {"type": "physical_transition", "step": 3, "executed_action": [0.] * 7},
        ]

    def test_stops_at_valid_drop_before_later_worker_actions(self):
        prefix, fault = post_fault_prefix(self.trace())
        self.assertEqual([event["step"] for event in prefix], [1, 2])
        self.assertEqual(fault["step"], 2)

    def test_rejects_invalid_drop_or_nonsequential_prefix(self):
        trace = self.trace()
        trace[2]["held_after"] = True
        with self.assertRaisesRegex(ValueError, "valid physical drop"):
            post_fault_prefix(trace)
        trace = self.trace()
        trace[1]["step"] = 3
        with self.assertRaisesRegex(ValueError, "Nonsequential"):
            post_fault_prefix(trace)


if __name__ == "__main__":
    unittest.main()
