import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from sep.revision_goal_records import build_revision_goal_records


def record(ep, split="train", role="worker", instruction=None, **extra):
    return {"episode_id": ep, "timestep": 0, "split": split, "role": role,
            "instruction": instruction or f"place {ep}", "action": [0.1, 0.2],
            "images": {"front": "/data/images/front.png"}, **extra}


class RevisionGoalRecordsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.correction = self.root / "parent-correction"
        self.demonstration = self.root / "parent-demonstration"
        self.output = self.root / "revision"
        self.calls = []
        fake = types.ModuleType("sep.cup_goals")

        def revise(instruction, mode):
            self.calls.append((instruction, mode))
            if mode == "original_task":
                return instruction
            if mode != "regrasp_then_finish_v1":
                raise ValueError("unknown mode")
            return instruction + " [regrasp goal]"

        fake.revised_worker_instruction = revise
        self.module_patch = patch.dict("sys.modules", {"sep.cup_goals": fake})
        self.module_patch.start()

    def tearDown(self):
        self.module_patch.stop()
        self.temp.cleanup()

    def write_parent(self, directory, rows):
        directory.mkdir()
        (directory / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (directory / "manifest.json").write_text(json.dumps({
            "kind": "custom_cup_expert_collection", "train_eligible": True,
            "history_steps": 8, "num_images": 4, "normalization_key": "cup_controller_bounds_v1",
        }))
        for name in ("normalization.json", "base-normalization.json"):
            (directory / name).write_text('{"kept": true}\n')

    def parents(self):
        shared = [record("anchor-0"), record("anchor-1")]
        correction_only = [record("corr-0", labels=[1]), record("corr-1", labels=[2])]
        demonstration_only = [record("demo-0", labels=[3]), record("demo-1", labels=[4])]
        untouched = [record("supervisor", role="supervisor"),
                     record("dev-worker", split="dev"), record("test-worker", split="test")]
        self.write_parent(self.correction, shared + correction_only + untouched)
        self.write_parent(self.demonstration, shared + demonstration_only + untouched)

    def test_rewrites_only_each_arms_nonshared_training_workers(self):
        self.parents()
        result = build_revision_goal_records(str(self.correction / "records.jsonl"),
                                             str(self.demonstration / "records.jsonl"), str(self.output))
        self.assertEqual(result["shared_anchor_count"], 2)
        self.assertEqual(result["correction_changed_count"], 2)
        self.assertEqual(result["demonstration_changed_count"], 2)
        self.assertEqual(result["targeted_train_worker_count"], 4)
        self.assertEqual(result["changed_train_worker_count"], 4)
        self.assertEqual(len(self.calls), 4)
        for parent, child, unique in ((self.correction, self.output / "correction", {"corr-0", "corr-1"}),
                                      (self.demonstration, self.output / "demonstration", {"demo-0", "demo-1"})):
            old = [json.loads(line) for line in (parent / "records.jsonl").read_text().splitlines()]
            new = [json.loads(line) for line in (child / "records.jsonl").read_text().splitlines()]
            self.assertEqual(len(old), len(new))
            for before, after in zip(old, new):
                if before["episode_id"] in unique:
                    self.assertEqual(set(before), set(after))
                    expected = dict(before, instruction=before["instruction"] + " [regrasp goal]")
                    self.assertEqual(after, expected)
                else:
                    self.assertEqual(after, before)
            self.assertEqual((child / "normalization.json").read_bytes(),
                             (parent / "normalization.json").read_bytes())
            self.assertEqual((child / "base-normalization.json").read_bytes(),
                             (parent / "base-normalization.json").read_bytes())
            manifest = json.loads((child / "manifest.json").read_text())
            self.assertTrue(manifest["train_eligible"])
            self.assertEqual(manifest["goal_revision_training"]["shared_anchor_count"], 2)
            self.assertEqual(manifest["records_path"], str(child / "records.jsonl"))
        # Parents were not rewritten.
        self.assertNotIn("[regrasp goal]", (self.correction / "records.jsonl").read_text())

    def test_rejects_mismatched_shared_anchor(self):
        self.parents()
        rows = [json.loads(line) for line in (self.demonstration / "records.jsonl").read_text().splitlines()]
        rows[0]["action"] = [9]
        (self.demonstration / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "shared train-worker anchor differs"):
            build_revision_goal_records(str(self.correction / "records.jsonl"),
                                        str(self.demonstration / "records.jsonl"), str(self.output))

    def test_rejects_unequal_arm_specific_counts(self):
        self.parents()
        rows = [json.loads(line) for line in (self.demonstration / "records.jsonl").read_text().splitlines()]
        rows.pop(2)
        (self.demonstration / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "exactly as many"):
            build_revision_goal_records(str(self.correction / "records.jsonl"),
                                        str(self.demonstration / "records.jsonl"), str(self.output))

    def test_requires_matching_normalization_artifacts(self):
        self.parents()
        (self.demonstration / "base-normalization.json").unlink()
        with self.assertRaisesRegex(ValueError, "both parent collections must contain base-normalization.json"):
            build_revision_goal_records(str(self.correction / "records.jsonl"),
                                        str(self.demonstration / "records.jsonl"), str(self.output))

    def test_identical_mode_records_zero_actual_changes(self):
        self.parents()
        result = build_revision_goal_records(str(self.correction / "records.jsonl"),
                                             str(self.demonstration / "records.jsonl"),
                                             str(self.output), mode="original_task")
        self.assertEqual(result["targeted_train_worker_count"], 4)
        self.assertEqual(result["changed_train_worker_count"], 0)
        for arm in ("correction", "demonstration"):
            manifest = json.loads((self.output / arm / "manifest.json").read_text())
            meta = manifest["goal_revision_training"]
            self.assertEqual(meta["targeted_train_worker_count"], 2)
            self.assertEqual(meta["changed_train_worker_count"], 0)


if __name__ == "__main__":
    unittest.main()
