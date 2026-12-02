"""Standard-library checks for the rendered-frame data contract."""
import math
import unittest

from sep.rendered_frames import (
    camera_intrinsics,
    expected_device_command,
    rotate_xy,
    validate_rendered_records,
    world_to_camera_xy,
)


def _row(side, condition, *, yaw, target, eef=(0.0, 0.0)):
    camera_position = [math.cos(yaw), math.sin(yaw), 1.0]
    camera_rotation = [[-math.sin(yaw), 0.0, math.cos(yaw)],
                       [math.cos(yaw), 0.0, math.sin(yaw)],
                       [0.0, 1.0, 0.0]]
    return {
        "record_id": f"{condition}-{side}", "record_type": "imitation",
        "scene_id": "scene-1", "scene_family": "family-1", "split": "discovery",
        "condition": condition, "pair_id": condition, "pair_side": side,
        "actor_inputs": {"rgb_path": "images/f.png", "goal_language": "Move the cup."},
        "evaluator_only": {"camera_yaw_rad": yaw,
                           "camera_position_world_m": camera_position,
                           "camera_rotation_world_from_camera": camera_rotation,
                           "eef_world_position_m": [*eef, 0.8],
                           "target_world_position_m": [*target, 0.8]},
    }


class RenderedFrameSpecTests(unittest.TestCase):
    def test_rotation_round_trip_and_camera_projection(self):
        vector = (0.13, -0.21)
        projected = world_to_camera_xy(vector, math.radians(37))
        recovered = rotate_xy(projected, math.radians(37))
        for actual, expected in zip(recovered, vector):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_intrinsics_are_pinhole_and_centered(self):
        intr = camera_intrinsics(128, 96, 50)
        focal = 96 / (2 * math.tan(math.radians(25)))
        self.assertAlmostEqual(intr["fx_px"], focal, places=5)
        self.assertAlmostEqual(intr["fy_px"], focal, places=5)
        self.assertEqual((intr["cx_px"], intr["cy_px"]), (64, 48))
        with self.assertRaises(ValueError):
            camera_intrinsics(0, 96, 50)

    def test_per_device_mapping_applies_to_signed_displacement(self):
        self.assertEqual(expected_device_command((.12, -.08), {"x": -1, "y": 1}),
                         {"x": -.12, "y": -.08})

    def test_pinhole_projection_uses_full_camera_extrinsics(self):
        # A world vertical displacement has both image-horizontal and
        # image-vertical components under this oblique camera pose.
        from sep.rendered_frames import project_world_point
        rotation = [[0.0, -0.6, 0.8], [1.0, 0.0, 0.0], [0.0, 0.8, 0.6]]
        intr = camera_intrinsics(128, 96, 50)
        u, v, depth = project_world_point((0, .2, 0), (0, 0, 2), rotation, intr)
        self.assertAlmostEqual(depth, 1.2)
        self.assertNotAlmostEqual(u, intr["cx_px"])
        self.assertNotAlmostEqual(v, intr["cy_px"])

    def test_camera_only_and_target_only_interventions_hold_other_state_fixed(self):
        rows = [
            _row("a", "camera_only", yaw=.1, target=(.2, .1)),
            _row("b", "camera_only", yaw=.5, target=(.2, .1)),
            _row("a", "target_only", yaw=.1, target=(.1, .1)),
            _row("b", "target_only", yaw=.1, target=(-.1, .1)),
        ]
        validate_rendered_records(rows)

    def test_state_change_outside_the_named_intervention_is_rejected(self):
        rows = [
            _row("a", "camera_only", yaw=.1, target=(.2, .1)),
            _row("b", "camera_only", yaw=.5, target=(.3, .1)),
        ]
        with self.assertRaisesRegex(ValueError, "camera-only"):
            validate_rendered_records(rows)

    def test_evaluator_labels_cannot_leak_into_actor_record(self):
        rows = [_row("a", "camera_only", yaw=.1, target=(.2, .1)),
                _row("b", "camera_only", yaw=.5, target=(.2, .1))]
        rows[0]["actor_inputs"]["device_sign_mapping"] = {"x": 1, "y": -1}
        with self.assertRaisesRegex(ValueError, "leaked"):
            validate_rendered_records(rows)

    def test_scene_family_cannot_cross_split(self):
        rows = [_row("a", "camera_only", yaw=.1, target=(.2, .1)),
                _row("b", "camera_only", yaw=.5, target=(.2, .1))]
        rows[1]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "family leaks"):
            validate_rendered_records(rows)


if __name__ == "__main__":
    unittest.main()
