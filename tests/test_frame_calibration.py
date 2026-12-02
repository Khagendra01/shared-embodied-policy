"""Stdlib tests for actor-visible V4 camera calibration metadata."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from sep.frame_calibration import CAMERA_KEYS, VERSION, prepare_camera_calibrated_records
from sep.transfer_records import build_transfer_records
from sep.transfer_training import calibration_prompt


def camera(yaw, sentinel=None):
    value = {
        "camera_position_world_m": [round(yaw, 3), 0.9, 1.2],
        "camera_rotation_world_from_camera": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "camera_intrinsics": {"model": "pinhole", "width_px": 128, "height_px": 128,
                              "fx_px": 137.2, "fy_px": 137.2, "cx_px": 64.0, "cy_px": 64.0},
        "camera_id": "view",
    }
    if sentinel is not None:
        value["device_sign_mapping"] = sentinel
    return value


def fixture_rows():
    commands = [{"x": .035, "y": 0.}, {"x": 0., "y": -.035},
                {"x": -.035, "y": 0.}, {"x": 0., "y": .035}]
    history, calibration = [], []
    position = [0., 0.]
    for i, command in enumerate(commands):
        after = [position[0] + command["x"], position[1] - command["y"]]
        history.append({
            "command_numeric_device_axes_m": command,
            "eef_before_position_robot_base_xy_m": position[:],
            "eef_after_position_robot_base_xy_m": after[:],
            "eef_before_pixel_xy": [63.5, 63.5], "eef_after_pixel_xy": [59.0, 63.5],
            "rgb_before_path": f"images/cal-{i}-before.png", "rgb_after_path": f"images/cal-{i}-after.png",
            "camera_calibration": {"yaw_rad": .3, "intrinsics": {"width_px": 128, "height_px": 128}},
        })
        calibration.append({"record_id": f"cal-{i}", "record_type": "calibration", "pair_side": str(i),
            "scene_id": "s0", "scene_family": "f0", "device_id": "d0", "split": "dev",
            "asset_path": f"images/cal-{i}-after.png",
            "actor_inputs": {"rgb_path": f"images/cal-{i}-after.png",
                             "observed_eef_image": f"images/cal-{i}-after.png",
                             "command_numeric_device_axes_m": command,
                             "calibration_observations": copy.deepcopy(history)},
            "evaluator_only": {**camera(.3), "device_sign_mapping": {"x": 1, "y": -1},
                                "eef_world_position_m": [99, 99, 99], "target_world_position_m": [88, 88, 88]}})
        position = after
    imitations = []
    for side, yaw in (("a", .3), ("b", .7)):
        imitations.append({"record_id": f"im-{side}", "record_type": "imitation", "pair_id": "p0",
            "pair_side": side, "condition": "camera_only", "scene_id": "s0", "scene_family": "f0",
            "device_id": "d0", "split": "dev", "asset_path": f"images/{side}.png",
            "actor_inputs": {"rgb_path": f"images/{side}.png", "goal_language": "Move the cup.",
                             "calibration_observations": copy.deepcopy(history)},
            "evaluator_only": {**camera(yaw), "device_sign_mapping": {"x": 1, "y": -1},
                "action_label_device_axes_m": {"x": .04, "y": -.03},
                "required_robot_base_displacement_m": [.04, -.03],
                "target_world_position_m": [8, 8, 8]}})
    transitions = []
    commands = [{"x": .02, "y": -.03}, {"x": .03, "y": -.02},
                {"x": -.02, "y": .03}, {"x": -.03, "y": .02}]
    for split in ("discovery", "test"):
        for i, command in enumerate(commands):
            transitions.append({"record_id": f"transition-{split}-{i}", "record_type": "inverse_dynamics",
                "scene_id": f"transition-{split}", "scene_family": f"family-{split}", "split": split,
                "device_id": f"device-{split}", "asset_path": "images/transition.png",
                "actor_inputs": {"rgb_path": "images/transition.png",
                    "transition_images": ["images/origin.png", "images/transition.png"],
                    "calibration_observations": copy.deepcopy(history)},
                "evaluator_only": {**camera(.3), "device_sign_mapping": {"x": 1, "y": -1},
                    "numerical_command_device_axes_m": command,
                    "observed_displacement_robot_base_m": [command["x"], -command["y"]],
                    "observed_pixel_delta": [2., -3.]}})
    return [*calibration, *imitations, *transitions]


class FrameCalibrationTests(unittest.TestCase):
    def prepare(self, root):
        source = root / "records.jsonl"
        rows = fixture_rows()
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        original_bytes = source.read_bytes()
        output = root / "v4"
        report = prepare_camera_calibrated_records(source, output)
        prepared = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
        return rows, source, original_bytes, report, prepared

    def test_v4_preserves_evaluator_and_original_files_and_uses_absolute_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            originals, source, original_bytes, report, rows = self.prepare(root)
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertEqual(report["kind"], VERSION)
            self.assertTrue(report["evaluator_labels_unchanged"])
            self.assertFalse(report["positive_transfer_claim"])
            for old, new in zip(originals, rows):
                self.assertEqual(old["evaluator_only"], new["evaluator_only"])
                self.assertEqual(new["dataset_version"], VERSION)
                self.assertTrue(new["actor_inputs"]["rgb_path"].startswith(str(root) + "/"))
                self.assertEqual(set(new["actor_inputs"]) - set(old["actor_inputs"]), {
                    "camera_calibration", "pixel_coordinate_frame", "toy_marker_center_heights_m"})
            self.assertTrue(rows[0]["actor_inputs"]["observed_eef_image"].startswith(str(root) + "/"))
            for probe in rows[0]["actor_inputs"]["calibration_observations"]:
                self.assertTrue(probe["rgb_before_path"].startswith(str(root) + "/"))
                self.assertTrue(probe["rgb_after_path"].startswith(str(root) + "/"))
                self.assertEqual(set(probe) - set(fixture_rows()[0]["actor_inputs"][
                    "calibration_observations"][0]), {"before_camera_calibration", "after_camera_calibration"})
            self.assertFalse(report["images_copied"])

    def test_only_whitelisted_sensor_metadata_added_not_evaluator_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, _, _, rows = self.prepare(Path(temp))
            for row in rows:
                actor = row["actor_inputs"]
                self.assertEqual(set(actor["camera_calibration"]), set(CAMERA_KEYS))
                self.assertNotIn("target_world_position_m", actor)
                self.assertNotIn("device_sign_mapping", actor["camera_calibration"])
                self.assertEqual(actor["toy_marker_center_heights_m"]["eef_marker_center"], .85)
                self.assertEqual(actor["toy_marker_center_heights_m"]["target_marker_center"], .82)
            probes = rows[0]["actor_inputs"]["calibration_observations"]
            self.assertEqual(probes[0]["before_camera_calibration"], camera(.3))
            self.assertEqual(probes[0]["after_camera_calibration"], camera(.3))

    def test_tf_crop_transform_maps_raw_center_to_model_center(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, _, report, rows = self.prepare(Path(temp))
            pixel = rows[1]["actor_inputs"]["pixel_coordinate_frame"]
            affine = pixel["transform"]["raw_to_model"]
            center = 63.5 * affine["u_model_px"]["scale"] + affine["u_model_px"]["offset"]
            self.assertAlmostEqual(center, 111.5, places=10)
            self.assertAlmostEqual(affine["u_model_px"]["scale"], 223 / (128 * (0.9 ** .5) - (0.9 ** .5)), places=10)
            self.assertEqual(report["pixel_coordinates_preserved_raw"], True)

    def test_transfer_arm_pose_alignment_for_pair_and_duplicate_goal_image(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, _, _, rows = self.prepare(Path(temp))
            arms = build_transfer_records(rows)["arms"]
            goal_b = next(row for row in arms["goal_readout_dev"] if row["record_id"] == "im-b-goal-readout")
            self.assertEqual(goal_b["actor_inputs"]["images"][0], goal_b["actor_inputs"]["images"][1])
            self.assertEqual(goal_b["actor_inputs"]["image_camera_calibrations"], [camera(.7)] * 2)
            qa = arms["relevant_language_train"]
            self.assertEqual(len(qa), 2)
            self.assertTrue(all(row["actor_inputs"]["image_camera_calibrations"] ==
                                [camera(.3), camera(.7)] for row in qa))
            numeric = arms["intact_inverse_dynamics"]
            self.assertEqual(len(numeric), 4)
            self.assertTrue(all(row["actor_inputs"]["image_camera_calibrations"] ==
                                [camera(.3)] * 2 for row in numeric))
            self.assertFalse(build_transfer_records(rows)["language_to_action_ready"])

    def test_prompt_gets_only_allowlisted_v4_geometry(self):
        actor = {"instruction": "Infer action.", "camera_calibration": camera(.3),
            "image_camera_calibrations": [camera(.3)],
            "pixel_coordinate_frame": {"raw_frame": {"width_px": 128, "height_px": 128,
                "coordinate_origin": "top_left", "pixel_coordinates": "continuous_centroid",
                "secret": "not copied"}, "model_input_frame": {"width_px": 224, "height_px": 224},
                "transform": {"kind": "affine", "crop_area_fraction": .9,
                    "raw_to_model": {"u_model_px": {"scale": 1.8, "offset": -6, "secret": "x"}}}},
            "toy_marker_center_heights_m": {"eef_marker_center": .85, "target_marker_center": .82,
                                             "scope": "global", "target_world_position_m": "secret"},
            "images": ["secret-path.png"],
            "calibration_observations": [{"eef_before_pixel_xy": [1, 2],
                "before_camera_calibration": {**camera(.3), "target_world_position_m": "secret"}}]}
        prompt = calibration_prompt(actor)
        self.assertIn("Declared per-image camera calibrations", prompt)
        self.assertIn("raw_to_model", prompt)
        self.assertIn("before_camera_calibration", prompt)
        for secret in ("secret-path.png", "target_world_position_m", "device_sign_mapping", '"secret"'):
            self.assertNotIn(secret, prompt)


if __name__ == "__main__":
    unittest.main()
