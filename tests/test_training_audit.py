"""Standard-library tests for bounded audit fixture selection."""
import tempfile
import unittest
from pathlib import Path

from sep.training_audit import select_audit_rows


class TrainingAuditSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
            (self.root / name).write_bytes(b"fixture")

    def tearDown(self):
        self.temp.cleanup()

    def row(self, role, split, episode, image="a.jpg", timestep=0):
        return {"role": role, "split": split, "episode_id": episode, "timestep": timestep,
                "image_path": str(self.root / image)}

    def test_selects_one_deterministic_real_fixture_per_role_and_split(self):
        rows = [self.row(role, split, f"{role}-{split}-{i}", image)
                for role in ("supervisor", "worker")
                for split in ("test", "train", "dev")
                for i, image in ((1, "b.jpg"), (0, "a.jpg"))]
        selected = select_audit_rows(rows)
        self.assertEqual(len(selected["supervisor"]), 3)
        self.assertEqual(len(selected["worker"]), 3)
        self.assertEqual([row["split"] for row in selected["supervisor"]], ["dev", "test", "train"])
        self.assertTrue(all(Path(row["image_path"]).is_file() for group in selected.values() for row in group))

    def test_per_split_limit_and_missing_images(self):
        rows = [self.row(role, split, f"{role}-{split}-0", image="missing.jpg")
                for role in ("supervisor", "worker") for split in ("train", "dev", "test")]
        rows += [self.row("supervisor", "train", f"sup-train-{i}", image)
                 for i, image in ((2, "b.jpg"), (1, "a.jpg"))]
        rows += [self.row("worker", split, f"worker-{split}", "c.jpg")
                 for split in ("train", "dev", "test")]
        selected = select_audit_rows(rows, per_role_split=1)
        train = [row for row in selected["supervisor"] if row["split"] == "train"]
        self.assertEqual(len(train), 1)
        self.assertEqual(train[0]["episode_id"], "sup-train-1")

    def test_empty_role_is_rejected(self):
        only_supervisors = [self.row("supervisor", split, f"sup-{split}")
                            for split in ("train", "dev", "test")]
        with self.assertRaisesRegex(ValueError, "worker"):
            select_audit_rows(only_supervisors)

    def test_limit_must_be_positive_integer(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            select_audit_rows([], per_role_split=0)


if __name__ == "__main__":
    unittest.main()
