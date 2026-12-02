import inspect
import unittest

from sep.calibrated_inverse_baseline import _device_signs, _project, predict_inverse_command


class CalibratedInverseBaselineTests(unittest.TestCase):
    def test_infers_consistent_device_axis_signs_from_observed_states(self):
        probes = [
            {"command_numeric_device_axes_m": {"x": .035, "y": 0},
             "eef_before_position_robot_base_xy_m": [0, 0], "eef_after_position_robot_base_xy_m": [-.035, 0]},
            {"command_numeric_device_axes_m": {"x": 0, "y": .035},
             "eef_before_position_robot_base_xy_m": [-.035, 0], "eef_after_position_robot_base_xy_m": [-.035, .035]},
            {"command_numeric_device_axes_m": {"x": -.035, "y": 0},
             "eef_before_position_robot_base_xy_m": [-.035, .035], "eef_after_position_robot_base_xy_m": [0, .035]},
            {"command_numeric_device_axes_m": {"x": 0, "y": -.035},
             "eef_before_position_robot_base_xy_m": [0, .035], "eef_after_position_robot_base_xy_m": [0, 0]},
        ]
        self.assertEqual(_device_signs(probes), {"x": -1, "y": 1})

    def test_rejects_conflicting_calibration_signs(self):
        probes = [
            {"command_numeric_device_axes_m": {"x": .1, "y": 0}, "eef_before_position_robot_base_xy_m": [0, 0], "eef_after_position_robot_base_xy_m": [.1, 0]},
            {"command_numeric_device_axes_m": {"x": -.1, "y": 0}, "eef_before_position_robot_base_xy_m": [0, 0], "eef_after_position_robot_base_xy_m": [.1, 0]},
            {"command_numeric_device_axes_m": {"x": 0, "y": .1}, "eef_before_position_robot_base_xy_m": [0, 0], "eef_after_position_robot_base_xy_m": [0, .1]},
        ]
        with self.assertRaisesRegex(ValueError, "inconsistent x"):
            _device_signs(probes)

    def test_homography_projection_uses_two_dimensional_projective_mapping(self):
        # x=(2u+3v+4)/(0.01u+0.02v+1), y=(-u+v+5)/(0.01u+0.02v+1)
        h = [2, 3, 4, -1, 1, 5, .01, .02]
        self.assertEqual(_project(h, [0, 0]), [4.0, 5.0])

    def test_actor_predictor_has_no_evaluator_parameter(self):
        self.assertEqual(list(inspect.signature(predict_inverse_command).parameters), ["actor", "root"])


if __name__ == "__main__":
    unittest.main()
