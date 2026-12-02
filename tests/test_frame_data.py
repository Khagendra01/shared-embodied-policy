import unittest
import math
from collections import Counter, defaultdict

from sep.frame_data import generate_frame_dataset, image_to_world, world_to_image


class FrameDataTests(unittest.TestCase):
    def test_camera_rotation_round_trip(self):
        vector = (0.43, -0.21)
        for yaw in (-2.4, -0.3, 0.0, 0.8, 2.1):
            recovered = image_to_world(world_to_image(vector, yaw), yaw)
            for actual, expected in zip(recovered, vector):
                self.assertAlmostEqual(actual, expected, places=12)

    def test_camera_only_and_target_only_intervention_invariants(self):
        rows, _ = generate_frame_dataset(seed=3)
        base = [r for r in rows if r["record_type"] == "imitation"]
        pairs = defaultdict(list)
        for row in base:
            pairs[row["pair_id"]].append(row)
        for pair in pairs.values():
            self.assertEqual(len(pair), 2)
            a, b = pair
            if a["condition"] == "camera_only":
                self.assertEqual(a["evaluator_only"]["robot_base_displacement_m"],
                                 b["evaluator_only"]["robot_base_displacement_m"])
                self.assertEqual(a["evaluator_only"]["target_world_position_m"],
                                 b["evaluator_only"]["target_world_position_m"])
                self.assertNotEqual(a["evaluator_only"]["camera_yaw_calibrated_deg"],
                                    b["evaluator_only"]["camera_yaw_calibrated_deg"])
            else:
                self.assertEqual(a["evaluator_only"]["camera_yaw_calibrated_deg"],
                                 b["evaluator_only"]["camera_yaw_calibrated_deg"])
                self.assertEqual(a["evaluator_only"]["robot_base_displacement_m"],
                                 b["evaluator_only"]["robot_base_displacement_m"])
                self.assertNotEqual(a["evaluator_only"]["target_world_position_m"],
                                    b["evaluator_only"]["target_world_position_m"])

    def test_action_observation_and_camera_geometry_are_consistent(self):
        rows, _ = generate_frame_dataset(seed=23)
        forward = [r for r in rows if r["record_type"] == "forward_dynamics"]
        inverse = [r for r in rows if r["record_type"] == "inverse_dynamics"]
        self.assertEqual(len(forward), len(inverse))
        for row in forward:
            ev = row["evaluator_only"]
            signs = ev["device_sign_mapping"]
            command = row["actor_inputs"]["action_command_device_axes_m"]
            observed = ev["observed_robot_displacement_world_m"]
            required = ev["required_robot_base_displacement_m"]
            image = ev["target_next_image_displacement_m"]
            for axis, i in (("x", 0), ("y", 1)):
                self.assertAlmostEqual(signs[axis] * command[axis], required[i], places=6)
                self.assertAlmostEqual(observed[i], required[i], places=6)
            yaw = math.radians(ev["camera_yaw_calibrated_deg"])
            expected_image = world_to_image(observed, yaw)
            for actual, expected in zip(image, expected_image):
                self.assertAlmostEqual(actual, expected, places=5)
            self.assertGreater(sum(abs(x) for x in required), 0.05)
        for row in inverse:
            self.assertEqual(row["task_direction"], "inverse_camera_calibration_and_action")
            self.assertIn("target_action_device_axes_m", row["evaluator_only"])
            recovered = image_to_world(
                row["actor_inputs"]["image_frame_displacement_m"],
                math.radians(row["actor_inputs"]["camera_yaw_calibrated_deg"]))
            for actual, expected in zip(recovered,
                                        row["evaluator_only"]["target_world_displacement_m"]):
                self.assertAlmostEqual(actual, expected, places=5)

    def test_family_and_scene_splits_are_disjoint_and_reproducible(self):
        rows_a, manifest_a = generate_frame_dataset(seed=11)
        rows_b, manifest_b = generate_frame_dataset(seed=11)
        self.assertEqual(rows_a, rows_b)
        self.assertEqual(manifest_a, manifest_b)
        split_families = manifest_a["split_by_scene_family"]
        for left, right in (("discovery", "dev"), ("discovery", "test"), ("dev", "test")):
            self.assertFalse(set(split_families[left]) & set(split_families[right]))
            self.assertFalse(set(manifest_a["scene_ids_by_split"][left]) &
                             set(manifest_a["scene_ids_by_split"][right]))
        family_to_split = {}
        for row in rows_a:
            previous = family_to_split.setdefault(row["scene_family"], row["split"])
            self.assertEqual(previous, row["split"])

    def test_shuffling_preserves_marginals_within_condition(self):
        rows, _ = generate_frame_dataset(seed=19)
        originals = defaultdict(list)
        shuffled = defaultdict(list)
        for row in rows:
            key = (row["scene_id"], row["split"], row["device_id"], row["condition"])
            if row["record_type"] == "imitation":
                label = row["evaluator_only"]["action_label_device_axes_m"]
                originals[key].append(tuple(label[axis] for axis in ("x", "y")))
            elif row["record_type"] == "action_label_shuffled":
                label = row["evaluator_only"]["action_label_device_axes_m"]
                shuffled[key].append(tuple(label[axis] for axis in ("x", "y")))
        self.assertEqual(set(originals), set(shuffled))
        for key in originals:
            self.assertEqual(Counter(originals[key]), Counter(shuffled[key]))

    def test_dynamics_are_distinct_and_fixture_is_explicit(self):
        rows, manifest = generate_frame_dataset()
        types = {row["record_type"] for row in rows}
        self.assertTrue({"imitation", "forward_dynamics", "inverse_dynamics"}.issubset(types))
        self.assertTrue(all(row["geometry"] == "analytic_2d_fixture" for row in rows))
        self.assertIn("not rendered images", manifest["interpretation"])
        self.assertFalse(manifest["train_eligible"])
        imitate = [row for row in rows if row["record_type"] == "imitation"]
        self.assertTrue(all("device_sign_mapping" not in row["actor_inputs"] for row in imitate))
        self.assertTrue(all("action_label_device_axes_m" not in row["actor_inputs"] for row in imitate))
        self.assertTrue(all(row["actor_inputs"]["goal_language"] == "Move the object toward the marked goal."
                            and len(row["actor_inputs"]["goal_language"]) ==
                            len(row["actor_inputs"]["matched_irrelevant_language"]) for row in imitate))
        self.assertTrue(any(row["evaluator_only"]["calibration_transition"] for row in imitate))
        devices = {}
        for row in imitate:
            device = row["device_id"]
            mapping = row["evaluator_only"]["device_sign_mapping"]
            self.assertEqual(devices.setdefault(device, mapping), mapping)
        self.assertTrue(all(value > 0 for value in manifest["shuffle_changed_fraction"].values()))


if __name__ == "__main__":
    unittest.main()
