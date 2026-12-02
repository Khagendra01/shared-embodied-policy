import unittest

from sep.cup_checkpoint_evaluation import LiftCheckpointTrigger


class LiftCheckpointTriggerTests(unittest.TestCase):
    def test_requires_descent_then_rise(self):
        trigger = LiftCheckpointTrigger(0.8)
        self.assertFalse(trigger.update(0.75))
        self.assertFalse(trigger.update(0.70))
        self.assertFalse(trigger.update(0.72))
        self.assertTrue(trigger.update(0.735))
        self.assertTrue(trigger.update(0.80))

    def test_rearmed_trigger_uses_smaller_descent_threshold(self):
        trigger = LiftCheckpointTrigger(0.7, descent_m=0.02, rise_m=0.035)
        self.assertFalse(trigger.update(0.679))
        self.assertFalse(trigger.update(0.70))
        self.assertTrue(trigger.update(0.715))

    def test_rejects_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            LiftCheckpointTrigger(0.8, descent_m=0)


if __name__ == "__main__":
    unittest.main()
