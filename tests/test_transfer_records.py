import copy
import unittest
from sep.transfer_records import build_transfer_records


class TransferRecordTests(unittest.TestCase):
    def rows(self):
        commands = [(0.035, 0), (0, .035), (-.035, 0), (0, -.035)]
        position = [0., 0.]
        history = []
        for i, command in enumerate(commands):
            after = [position[0] + command[0], position[1] - command[1]]
            history.append({"command_numeric_device_axes_m": dict(zip(["x", "y"], command)),
                            "eef_before_position_robot_base_xy_m": position,
                            "eef_after_position_robot_base_xy_m": after,
                            "eef_before_pixel_xy": position, "eef_after_pixel_xy": after,
                            "rgb_before_path": f"images/{i}.png", "rgb_after_path": f"images/{i+1}.png",
                            "camera_calibration": {"yaw_rad": .2}})
            position = after
        return [{"record_type": "calibration", "pair_side": str(i), "record_id": f"probe-{i}",
                 "scene_id": "s1", "scene_family": "f1", "device_id": "d1", "split": "discovery",
                 "actor_inputs": {"calibration_observations": history,
                                  "command_numeric_device_axes_m": history[i]["command_numeric_device_axes_m"]},
                 "evaluator_only": {"device_sign_mapping": {"x": 1, "y": -1}}} for i in range(4)]

    def test_probe_index_survives_full_history_overwrite(self):
        r = build_transfer_records(self.rows())
        arm = r["arms"]["intact_inverse_dynamics"]
        self.assertEqual(len({tuple(x["targets"]["command_m"]) for x in arm}), 4)
        self.assertTrue(all("command_m" not in x["actor_inputs"] for x in arm))

    def test_shuffled_labels_preserve_device_marginal_and_change_every_pair(self):
        r = build_transfer_records(self.rows())["arms"]
        intact = [x["targets"]["command_m"] for x in r["intact_inverse_dynamics"]]
        shuffled = [x["targets"]["command_m"] for x in r["shuffled_inverse_dynamics"]]
        self.assertCountEqual(intact, shuffled)
        self.assertTrue(all(a != b for a, b in zip(intact, shuffled)))

    def test_corrupted_command_rejected(self):
        rows = copy.deepcopy(self.rows())
        rows[0]["actor_inputs"]["command_numeric_device_axes_m"] = {"x": 0, "y": -.035}
        with self.assertRaises(ValueError):
            build_transfer_records(rows)

    def test_calibration_excludes_the_predicted_probe(self):
        arms = build_transfer_records(self.rows())["arms"]
        for row in arms["intact_inverse_dynamics"]:
            context = row["actor_inputs"]["calibration_observations"]
            self.assertEqual(len(context), 3)
            target = row["targets"]["command_m"]
            self.assertNotIn(dict(zip(["x", "y"], target)),
                             [p["command_numeric_device_axes_m"] for p in context])
        for intact, passive, shuffled in zip(arms["intact_inverse_dynamics"],
                                             arms["matched_passive_pixel_dynamics"],
                                             arms["shuffled_inverse_dynamics"]):
            self.assertEqual(intact["actor_inputs"]["calibration_observations"],
                             passive["actor_inputs"]["calibration_observations"])
            self.assertEqual(intact["actor_inputs"], shuffled["actor_inputs"])

    def test_independent_predictions_use_full_separate_calibration(self):
        rows = self.rows()
        history = rows[0]["actor_inputs"]["calibration_observations"]
        for index in range(4):
            command = {"x": .02 + index * .003, "y": -.018 - index * .002}
            rows.append({"record_id": f"independent-{index}", "record_type": "inverse_dynamics",
                "scene_id": "s1", "scene_family": "f1", "device_id": "d1", "split": "discovery",
                "actor_inputs": {"transition_images": ["origin.png", f"prediction-{index}.png"],
                                 "calibration_observations": history},
                "evaluator_only": {"numerical_command_device_axes_m": command,
                    "device_sign_mapping": {"x": 1, "y": -1},
                    "observed_displacement_robot_base_m": [command["x"], -command["y"]],
                    "observed_pixel_delta": [index, -index]}})
        result = build_transfer_records(rows)
        self.assertTrue(result["independent_prediction_transitions"])
        self.assertGreater(result["context_only_empirical_rmse_floor_m"], 0.)
        arm = result["arms"]["intact_inverse_dynamics"]
        self.assertEqual(len(arm), 4)
        for row in arm:
            self.assertEqual(len(row["actor_inputs"]["calibration_observations"]), 4)
            self.assertNotIn("observed_displacement_robot_base_m", row["actor_inputs"])
        self.assertFalse(build_transfer_records(self.rows())["action_to_language_ready"])
        self.assertEqual(build_transfer_records(self.rows())["context_only_empirical_rmse_floor_m"], 0.)

    def test_readiness_requires_discovery_and_heldout_independent_motor_data_and_qa(self):
        rows = self.rows()
        history = rows[0]["actor_inputs"]["calibration_observations"]
        for split in ("discovery", "test"):
            for index in range(4):
                command = {"x": .02 + index * .003, "y": -.018 - index * .002}
                rows.append({"record_id": f"{split}-{index}", "record_type": "inverse_dynamics",
                    "scene_id": f"scene-{split}", "scene_family": f"family-{split}",
                    "device_id": f"device-{split}", "split": split,
                    "actor_inputs": {"transition_images": ["origin.png", f"{split}-{index}.png"],
                                     "calibration_observations": history},
                    "evaluator_only": {"numerical_command_device_axes_m": command,
                        "device_sign_mapping": {"x": 1, "y": -1},
                        "observed_displacement_robot_base_m": [command["x"], -command["y"]],
                        "observed_pixel_delta": [index + 1, -(index + 1)]}})
        for side in ("a", "b"):
            rows.append({"record_id": f"qa-{side}", "record_type": "imitation",
                "condition": "camera_only", "pair_id": "qa-pair", "pair_side": side,
                "scene_id": "scene-qa", "scene_family": "family-qa", "device_id": "device-qa",
                "split": "test", "actor_inputs": {"rgb_path": f"{side}.png",
                    "calibration_observations": history},
                "evaluator_only": {"action_label_device_axes_m": {"x": .02, "y": -.01},
                    "required_robot_base_displacement_m": [.1, -.1]}})

        result = build_transfer_records(rows)
        self.assertTrue(result["action_to_language_ready"])
        arms = result["arms"]
        self.assertTrue(arms["intact_inverse_dynamics"])
        self.assertTrue(arms["matched_passive_pixel_dynamics"])
        self.assertTrue(arms["shuffled_inverse_dynamics"])
        self.assertTrue(arms["inverse_dynamics_test"])
        self.assertTrue(arms["language_test"])

    def test_discovery_only_independent_motor_data_is_not_ready(self):
        rows = self.rows()
        history = rows[0]["actor_inputs"]["calibration_observations"]
        for index in range(4):
            command = {"x": .02 + index * .003, "y": -.018 - index * .002}
            rows.append({"record_id": f"discovery-{index}", "record_type": "inverse_dynamics",
                "scene_id": "scene-discovery", "scene_family": "family-discovery",
                "device_id": "device-discovery", "split": "discovery",
                "actor_inputs": {"transition_images": ["origin.png", f"discovery-{index}.png"],
                                 "calibration_observations": history},
                "evaluator_only": {"numerical_command_device_axes_m": command,
                    "device_sign_mapping": {"x": 1, "y": -1},
                    "observed_displacement_robot_base_m": [command["x"], -command["y"]],
                    "observed_pixel_delta": [index + 1, -(index + 1)]}})
        self.assertFalse(build_transfer_records(rows)["action_to_language_ready"])

    def test_goal_readout_and_matched_irrelevant_language_arms(self):
        rows = self.rows()
        history = rows[0]["actor_inputs"]["calibration_observations"]
        for split in ("discovery", "dev", "test"):
            for index in range(4):
                command = {"x": .02 + index * .003, "y": -.018 - index * .002}
                rows.append({"record_id": f"motor-{split}-{index}", "record_type": "inverse_dynamics",
                    "scene_id": f"motor-scene-{split}", "scene_family": f"motor-family-{split}",
                    "device_id": f"motor-device-{split}", "split": split,
                    "actor_inputs": {"transition_images": ["origin.png", f"motor-{split}-{index}.png"],
                                     "calibration_observations": history},
                    "evaluator_only": {"numerical_command_device_axes_m": command,
                        "device_sign_mapping": {"x": 1, "y": -1},
                        "observed_displacement_robot_base_m": [command["x"], -command["y"]],
                        "observed_pixel_delta": [index + 1, -(index + 1)]}})
            for side in ("a", "b"):
                rows.append({"record_id": f"imitation-{split}-{side}", "record_type": "imitation",
                    "condition": "camera_only", "pair_id": f"pair-{split}", "pair_side": side,
                    "scene_id": f"imitation-scene-{split}", "scene_family": f"imitation-family-{split}",
                    "device_id": f"imitation-device-{split}", "split": split,
                    "actor_inputs": {"rgb_path": f"{split}-{side}.png",
                        "calibration_observations": history},
                    "evaluator_only": {"action_label_device_axes_m":
                        ({"x": .02, "y": -.01} if side == "a" else {"x": -.02, "y": .01}),
                        "required_robot_base_displacement_m": [.1, -.1]}})

        result = build_transfer_records(rows)
        self.assertTrue(result["action_to_language_ready"])
        arms = result["arms"]
        self.assertEqual([len(arms[f"goal_readout_{split}"]) for split in
                          ("discovery", "dev", "test")], [2, 2, 2])
        for split in ("discovery", "dev", "test"):
            readouts = arms[f"goal_readout_{split}"]
            self.assertEqual({tuple(row["targets"]["command_m"]) for row in readouts},
                             {(.02, -.01), (-.02, .01)})
            self.assertEqual({row["actor_inputs"]["images"][0] for row in readouts},
                             {f"{split}-a.png", f"{split}-b.png"})
            for row in readouts:
                self.assertEqual(row["actor_inputs"]["images"],
                                 [row["actor_inputs"]["images"][0]] * 2)
                self.assertEqual(row["actor_inputs"]["calibration_observations"], history)
                self.assertEqual(row["actor_inputs"]["instruction"],
                    "Move the marker to the target; predict the numeric device command in meters.")
                serialized_actor = repr(row["actor_inputs"])
                for forbidden in ("target_world_position", "required_robot_base_displacement",
                                  "action_label_device_axes", "device_sign_mapping"):
                    self.assertNotIn(forbidden, serialized_actor)
        relevant = arms["relevant_language_train"]
        irrelevant = arms["irrelevant_language_train"]
        self.assertEqual(len(irrelevant), len(relevant))
        self.assertCountEqual([r["targets"]["answer"] for r in irrelevant],
                              [r["targets"]["answer"] for r in relevant])
        for related, unrelated in zip(relevant, irrelevant):
            self.assertEqual(related["actor_inputs"]["images"], unrelated["actor_inputs"]["images"])
            self.assertEqual(related["actor_inputs"]["calibration_observations"],
                             unrelated["actor_inputs"]["calibration_observations"])
            self.assertEqual(related["targets"]["answer"], unrelated["targets"]["answer"])
        scenes = {split: {r["scene_id"] for r in arms[f"goal_readout_{split}"]}
                  for split in ("discovery", "dev", "test")}
        self.assertFalse(scenes["discovery"] & scenes["dev"])
        self.assertFalse(scenes["discovery"] & scenes["test"])
        self.assertFalse(scenes["dev"] & scenes["test"])
        self.assertFalse(result["language_to_action_ready"])
        self.assertTrue(result["language_control"]["format_matched"])
        self.assertFalse(result["language_control"]["token_counts_matched"])
