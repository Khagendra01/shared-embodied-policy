"""Stdlib-only checks for the shared training manifest and split contract."""
import json
import tempfile
import unittest
from pathlib import Path

from sep.shared_training import (BalancedSupervisorSampler, _adapter_component, _make_role_weights,
                                 _source_balancing_ready,
                                 load_manifest, split_by_episode, validate_record)


class SharedTrainingContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "frame.jpg").write_bytes(b"not decoded by contract validation")
        (self.root / "wrist.jpg").write_bytes(b"not decoded by contract validation")

    def tearDown(self):
        self.temp.cleanup()

    def row(self, role="supervisor", split="train", episode="ep1", **extra):
        row = {"role": role, "episode_id": episode, "family_id": f"family-{split}", "split": split,
               "timestep": 0, "instruction": "move the cup", "image_path": "frame.jpg",
               "proprio": [0] * 8, **extra}
        if role == "supervisor":
            row.update(decision="ACCEPT", event_type="progress")
        elif role == "worker":
            row.update(action_source="expert", action_units="normalized_dataset",
                       normalization_key="libero_spatial_no_noops",
                       normalized_actions=[[0] * 7 for _ in range(8)])
        return row

    def test_valid_supervisor_worker_and_retention(self):
        for row in (self.row(), self.row("worker"),
                    {"role": "language_retention", "episode_id": "lang", "family_id": "language",
                     "split": "train", "prompt": "Hi", "answer": "Hello"}):
            self.assertEqual(validate_record(row, base_dir=self.root)["role"], row["role"])

    def test_worker_rejects_raw_or_wrong_shape_actions(self):
        raw = self.row("worker", raw_controller_actions=[[0] * 7 for _ in range(8)])
        del raw["normalized_actions"]
        with self.assertRaisesRegex(ValueError, "normalized_actions"):
            validate_record(raw, base_dir=self.root)
        bad = self.row("worker")
        bad["normalized_actions"] = [[0] * 6 for _ in range(8)]
        with self.assertRaisesRegex(ValueError, "8x7"):
            validate_record(bad, base_dir=self.root)

    def actor_history(self, **updates):
        return {"version": "actor_window8_v1", "physical_steps_ago": 2,
                "image_path": "frame.jpg", "wrist_image_path": "wrist.jpg",
                "proprio": [0] * 8,
                "recent_controller_actions": [[0] * 7 for _ in range(2)], **updates}

    def test_actor_history_validates_offset_and_actions(self):
        row = self.row(actor_history=self.actor_history())
        normalized = validate_record(row, base_dir=self.root)
        self.assertEqual(normalized["actor_history"]["physical_steps_ago"], 2)
        bad = self.row(actor_history=self.actor_history(physical_steps_ago=9))
        with self.assertRaisesRegex(ValueError, "physical_steps_ago"):
            validate_record(bad, base_dir=self.root)
        bad = self.row(actor_history=self.actor_history(recent_controller_actions=[[0] * 7]))
        with self.assertRaisesRegex(ValueError, "count must equal"):
            validate_record(bad, base_dir=self.root)

    def test_actor_history_requires_both_existing_images(self):
        history = self.actor_history(wrist_image_path="missing-wrist.jpg")
        with self.assertRaisesRegex(ValueError, "wrist_image_path does not exist"):
            validate_record(self.row(actor_history=history), base_dir=self.root)

    def test_training_rejects_mixed_visual_history_rows_before_model_load(self):
        from sep.shared_training import train_shared
        records = []
        for role in ("supervisor", "worker"):
            for split in ("train", "dev", "test"):
                extra = {"wrist_image_path": "wrist.jpg"}
                if not (role == "worker" and split == "test"):
                    extra["actor_history"] = self.actor_history()
                records.append(self.row(role, split, f"{role}-{split}", **extra))
        manifest = self.root / "mixed-history.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "all include actor_history or none"):
            train_shared("unused", str(manifest), str(self.root / "out"))

    def test_invalid_role_image_and_explicit_split_rejected(self):
        bad = self.row()
        bad["role"] = "actor"
        with self.assertRaises(ValueError):
            validate_record(bad, base_dir=self.root)
        bad = self.row()
        bad["image_path"] = "missing.jpg"
        with self.assertRaisesRegex(ValueError, "does not exist"):
            validate_record(bad, base_dir=self.root)
        bad = self.row()
        bad["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "explicit"):
            validate_record(bad, base_dir=self.root)

    def test_manifest_skips_interventions_and_preserves_splits(self):
        records = [self.row(episode="train-a"), self.row(split="dev", episode="dev-a"),
                   self.row(split="test", episode="test-a"),
                   self.row("worker", episode="worker-a"),
                   self.row("worker", episode="intervention-a")]
        records[-1]["action_source"] = "intervention"
        path = self.root / "records.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        loaded = load_manifest(path, expected_normalization_key="libero_spatial_no_noops")
        self.assertEqual(len(loaded), 4)
        train, dev, test = split_by_episode(loaded)
        self.assertEqual([r["split"] for r in train], ["train", "train"])
        self.assertEqual([r["split"] for r in dev], ["dev"])
        self.assertEqual([r["split"] for r in test], ["test"])

    def test_parallel_manifest_validation_matches_serial_order_and_filtering(self):
        records = [self.row(episode=f"ep-{index}") for index in range(8)]
        skipped = self.row("worker", episode="skip-me")
        skipped["action_source"] = "intervention"
        records.insert(3, skipped)
        path = self.root / "parallel.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        serial = load_manifest(path)
        parallel = load_manifest(path, validation_workers=8)
        self.assertEqual(serial, parallel)
        self.assertEqual([r["episode_id"] for r in parallel],
                         [f"ep-{index}" for index in range(8)])

    def test_parallel_manifest_error_keeps_original_line_context(self):
        path = self.root / "invalid-parallel.jsonl"
        first = self.row(episode="valid")
        invalid = self.row(episode="invalid")
        invalid["split"] = "validation"
        path.write_text(json.dumps(first) + "\n" + json.dumps(invalid) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"invalid-parallel\.jsonl:2:.*explicit"):
            load_manifest(path, validation_workers=8)

    def test_parallel_manifest_still_rejects_duplicate_identity(self):
        path = self.root / "duplicate-parallel.jsonl"
        row = self.row(episode="duplicate")
        path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate episode/timestep/role"):
            load_manifest(path, validation_workers=8)

    def test_manifest_validation_worker_bound(self):
        path = self.root / "workers.jsonl"
        path.write_text(json.dumps(self.row()) + "\n", encoding="utf-8")
        for value in (0, 33, True):
            with self.assertRaisesRegex(ValueError, "validation_workers"):
                load_manifest(path, validation_workers=value)

    def test_family_group_cannot_cross_splits(self):
        a, b = self.row(episode="same"), self.row(split="test", episode="same")
        with self.assertRaisesRegex(ValueError, "crosses"):
            split_by_episode([a, b])

    def test_family_audit_spans_distinct_episode_ids(self):
        a = self.row(episode="episode-a")
        b = self.row(split="test", episode="episode-b")
        b["family_id"] = a["family_id"]
        with self.assertRaisesRegex(ValueError, "family group"):
            split_by_episode([a, b])

    def test_supervisor_sampling_balances_classes_present(self):
        rows = ([{"decision": "WAIT", "id": f"wait-{i}"} for i in range(30)] +
                [{"decision": "ACCEPT", "id": "accept"}] +
                [{"decision": "VERIFY", "id": f"verify-{i}"} for i in range(2)])
        sampler = BalancedSupervisorSampler(rows, seed=4)
        choices = [sampler.sample()["decision"] for _ in range(12)]
        self.assertEqual(choices.count("WAIT"), 4)
        self.assertEqual(choices.count("ACCEPT"), 4)
        self.assertEqual(choices.count("VERIFY"), 4)
        self.assertEqual(set(choices), {"WAIT", "ACCEPT", "VERIFY"})

    def test_default_supervisor_sampler_matches_legacy_sequence(self):
        import random
        rows = ([{"decision": "WAIT", "id": f"wait-{i}"} for i in range(5)] +
                [{"decision": "ACCEPT", "id": f"accept-{i}"} for i in range(3)] +
                [{"decision": "VERIFY", "id": "verify-0"}])
        decisions = ("ACCEPT", "REVISE", "VERIFY", "WAIT")
        by_decision = {decision: [row for row in rows if row["decision"] == decision]
                       for decision in decisions}
        classes = [decision for decision in decisions if by_decision[decision]]
        rng = random.Random(19)
        for decision_rows in by_decision.values():
            rng.shuffle(decision_rows)
        positions = {decision: 0 for decision in classes}
        expected = []
        for index in range(30):
            decision = classes[index % len(classes)]
            decision_rows = by_decision[decision]
            position = positions[decision]
            if position >= len(decision_rows):
                rng.shuffle(decision_rows)
                position = 0
            expected.append(decision_rows[position]["id"])
            positions[decision] = position + 1
        sampler = BalancedSupervisorSampler(rows, seed=19)
        actual = [sampler.sample()["id"] for _ in range(30)]
        self.assertEqual(actual, expected)

    def test_source_balancing_gives_minority_source_half_within_present_class(self):
        rows = ([{"decision": "ACCEPT", "source": "expert_collection", "id": f"e{i}"}
                 for i in range(60)] +
                [{"decision": "ACCEPT", "source": "on_policy_replay", "id": f"r{i}"}
                 for i in range(4)])
        sampler = BalancedSupervisorSampler(rows, seed=3, balance_sources=True)
        for _ in range(100):
            sampler.sample()
        self.assertEqual(sampler.source_sample_counts,
                         {"expert_collection": 50, "on_policy_replay": 50})

    def test_source_balancing_does_not_manufacture_absent_decision_classes(self):
        rows = ([{"decision": "ACCEPT", "source": "expert", "id": "e"},
                 {"decision": "ACCEPT", "source": "replay", "id": "r"}])
        sampler = BalancedSupervisorSampler(rows, seed=1, balance_sources=True)
        choices = [sampler.sample()["decision"] for _ in range(12)]
        self.assertEqual(set(choices), {"ACCEPT"})
        self.assertEqual(sampler.sample_counts, {"ACCEPT": 12})

    def test_source_balancing_requires_explicit_manifest_readiness(self):
        manifest_path = self.root / "manifest.json"
        self.assertFalse(_source_balancing_ready(manifest_path))
        manifest_path.write_text(json.dumps({"on_policy_supervisor_replay":
                                             {"ready_for_training": False}}))
        self.assertFalse(_source_balancing_ready(manifest_path))
        manifest_path.write_text(json.dumps({"on_policy_supervisor_replay":
                                             {"ready_for_training": True}}))
        self.assertTrue(_source_balancing_ready(manifest_path))

    def test_role_weight_overrides_allow_single_role_controls(self):
        weights = _make_role_weights(["supervisor", "worker"], 0.1,
                                     {"supervisor": 0.0, "worker": 1.0})
        self.assertEqual(weights, {"supervisor": 0.0, "worker": 1.0})
        with self.assertRaisesRegex(ValueError, "positive weight"):
            _make_role_weights(["supervisor", "worker"], 0.1,
                               {"supervisor": 0.0, "worker": 0.0})
        with self.assertRaisesRegex(ValueError, "finite"):
            _make_role_weights(["worker"], float("nan"), None)

    def test_adapter_parameter_components(self):
        self.assertEqual(_adapter_component("base.language_model.model.layers.3.q_proj.lora_A.weight"),
                         "language_transformer_blocks")
        self.assertEqual(_adapter_component("base.vision_backbone.q_proj.lora_B.weight"), "vision")
        self.assertEqual(_adapter_component("base.language_model.lm_head.lora_A.weight"), "language_other")


if __name__ == "__main__":
    unittest.main()
