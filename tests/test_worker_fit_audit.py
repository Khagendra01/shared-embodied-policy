import unittest

from sep.worker_fit_audit import _metrics


class WorkerFitMetricsTests(unittest.TestCase):
    def test_metrics_report_mae_sign_gripper_and_rotation(self):
        target = [[.2, -.1, 0., 0., 0., 0., -1.] for _ in range(8)]
        prediction = [[.1, -.2, .03, .2, -.1, .05, -.1] for _ in range(8)]
        result = _metrics(prediction, target)
        self.assertAlmostEqual(result["mae_all_8x7"], (.1 + .1 + .03 + .2 + .1 + .05 + .9) / 7)
        self.assertAlmostEqual(result["mae_first_step_7"], result["mae_all_8x7"])
        self.assertEqual(result["translation_sign_count"], 16)
        self.assertEqual(result["translation_sign_agreement"], 1.0)
        self.assertEqual(result["gripper_binary_command_agreement"], 1.0)
        self.assertAlmostEqual(result["mean_abs_rotation_prediction"], (.2 + .1 + .05) / 3)
        self.assertEqual(result["mean_abs_rotation_target"], 0.0)

    def test_metrics_rejects_bad_shape_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            _metrics([[0.0] * 7], [[0.0] * 7])
        bad = [[0.0] * 7 for _ in range(8)]
        bad[0][0] = float("nan")
        with self.assertRaises(ValueError):
            _metrics(bad, [[0.0] * 7 for _ in range(8)])


if __name__ == "__main__":
    unittest.main()
