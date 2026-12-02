"""Small standard-library-only contract tests for the custom cup task."""
import hashlib
import json
import unittest

from sep.cup_env import (CAMERA_MODELS, CONDITIONS, FAMILY_LAYOUTS, layout_family_id,
                         task_bddl, task_spec, validate_task_spec)


class CupTaskSpecTests(unittest.TestCase):
    def test_registered_splits_have_exact_asset_pair(self):
        for family in FAMILY_LAYOUTS:
            for condition in CONDITIONS:
                with self.subTest(family=family, condition=condition):
                    spec = task_spec(family, 3, condition)
                    self.assertEqual(spec["split"], family)
                    self.assertEqual(spec["objects"], {
                        "target": "red_coffee_mug", "receptacle": "wooden_tray"})
                    self.assertEqual(validate_task_spec(spec), [])

    def test_bddl_is_a_physical_pick_and_place_goal(self):
        problem = task_bddl(task_spec("train", 0, "clean"))
        for required in ("red_coffee_mug_1 - red_coffee_mug",
                         "wooden_tray_1 - wooden_tray",
                         "(On red_coffee_mug_1 kitchen_table_cup_start_region)",
                         "(In red_coffee_mug_1 wooden_tray_1_contain_region)"):
            with self.subTest(required=required):
                self.assertIn(required, problem)

    def test_spec_rejects_unknown_family_condition_and_seed(self):
        for kwargs in ({"family": "other", "scene_seed": 0, "condition": "clean"},
                       {"family": "train", "scene_seed": 0, "condition": "other"},
                       {"family": "train", "scene_seed": -1, "condition": "clean"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                task_spec(**kwargs)

    def test_camera_model_is_explicit_and_legacy_family_hash_is_stable(self):
        default = task_spec("dev", 0, "clean")
        explicit_legacy = task_spec("dev", 0, "clean", camera_model="pan_both_v1")
        orbital = task_spec("dev", 0, "clean", camera_model="orbit_external_v2")
        self.assertEqual(default["camera_model"], "pan_both_v1")
        self.assertEqual(layout_family_id(default), layout_family_id(explicit_legacy))
        old_layout = {field: default[field] for field in
                      ["cup_xy_m", "tray_xy_m", "camera_yaw_deg", "objects"]}
        old_hash = "cup-layout-" + hashlib.sha256(
            json.dumps(old_layout, sort_keys=True).encode()).hexdigest()[:16]
        self.assertEqual(layout_family_id(default), old_hash)
        self.assertNotEqual(layout_family_id(default), layout_family_id(orbital))
        self.assertEqual(CAMERA_MODELS, ("pan_both_v1", "orbit_external_v2"))
        self.assertEqual(validate_task_spec(orbital), [])

    def test_spec_rejects_unsupported_camera_model(self):
        with self.assertRaisesRegex(ValueError, "camera_model"):
            task_spec("train", 0, "clean", camera_model="silent_change")
        spec = task_spec("train", 0, "clean")
        spec["camera_model"] = "silent_change"
        self.assertTrue(any("camera_model" in problem for problem in validate_task_spec(spec)))

    def test_bad_positions_are_reported(self):
        spec = task_spec("dev", 0, "ambiguous")
        spec["cup_xy_m"] = [float("nan"), 0.0]
        self.assertIn("cup_xy_m must be a finite 2-D position in meters",
                      validate_task_spec(spec))

    def test_training_resets_cover_both_sides_without_changing_heldout_layout(self):
        self.assertLess(task_spec("train", 0, "clean")["cup_xy_m"][0], 0)
        self.assertGreater(task_spec("train", 1, "clean")["cup_xy_m"][0], 0)
        for family in ("dev", "test"):
            self.assertEqual(task_spec(family, 0, "clean")["cup_xy_m"],
                             task_spec(family, 1, "clean")["cup_xy_m"])


if __name__ == "__main__":
    unittest.main()
