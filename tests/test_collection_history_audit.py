import tempfile
import unittest
from pathlib import Path

from sep.actor_history import ACTOR_HISTORY_VERSION
from sep.collection_audit import _validate_png_header, audit_actor_history_metadata


def write_png_header(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + (224).to_bytes(4, "big") * 2)


def actor_row(root, timestep, prior_index, *, offset=None, past_filename_index=None):
    prior_index = prior_index if past_filename_index is None else past_filename_index
    offset = min(timestep, 8) if offset is None else offset
    # The fixture directory is episode-scoped; filenames are the contract under test.
    current_ext = root / f"{timestep:04d}-image_path.png"
    current_wrist = root / f"{timestep:04d}-wrist_image_path.png"
    prior_ext = root / f"{prior_index:04d}-image_path.png"
    prior_wrist = root / f"{prior_index:04d}-wrist_image_path.png"
    for path in (current_ext, current_wrist, prior_ext, prior_wrist):
        write_png_header(path)
    return {"role": "worker", "episode_id": "episode-a", "timestep": timestep,
            "image_path": str(current_ext), "wrist_image_path": str(current_wrist),
            "actor_history": {"version": ACTOR_HISTORY_VERSION,
                "physical_steps_ago": offset, "image_path": str(prior_ext),
                "wrist_image_path": str(prior_wrist), "proprio": [0.0] * 8,
                "recent_controller_actions": [[0.1] * 7 for _ in range(offset)]}}


class CollectionHistoryAuditTests(unittest.TestCase):
    def test_valid_history_uses_causal_names_and_counts_unique_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "episode-a"
            rows = [actor_row(root, 0, 0), actor_row(root, 2, 0)]
            current_at_zero = (Path(rows[0]["image_path"]), Path(rows[0]["wrist_image_path"]))
            self.assertEqual((Path(rows[1]["actor_history"]["image_path"]),
                              Path(rows[1]["actor_history"]["wrist_image_path"])), current_at_zero)
            result = audit_actor_history_metadata(rows,
                {"kind": "custom_cup_expert_collection", "history_steps": 8, "num_images": 4}, root.parent)
            self.assertEqual(result["history_rows"], 2)
            self.assertEqual(result["history_actions"], 2)
            self.assertEqual(result["history_images"], 2)
            self.assertTrue(result["causality_audited"])
            for image in result["history_image_paths"]:
                _validate_png_header(image)

    def test_rejects_mixed_missing_history_and_wrong_timestep_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "episode-a"
            first, second = actor_row(root, 0, 0), actor_row(root, 2, 0)
            manifest = {"kind": "custom_cup_expert_collection", "history_steps": 8, "num_images": 4}
            with self.assertRaisesRegex(ValueError, "missing actor_history"):
                audit_actor_history_metadata([first, {k: v for k, v in second.items() if k != "actor_history"}], manifest, root.parent)
            second["actor_history"]["physical_steps_ago"] = 1
            second["actor_history"]["recent_controller_actions"] = [[0.1] * 7]
            with self.assertRaisesRegex(ValueError, "offset is not causal"):
                audit_actor_history_metadata([first, second], manifest, root.parent)

    def test_rejects_wrong_prior_filename_even_if_offset_is_valid(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "episode-a"
            row = actor_row(root, 3, 2, past_filename_index=1)
            with self.assertRaisesRegex(ValueError, "filenames do not match"):
                audit_actor_history_metadata([row],
                    {"kind": "custom_cup_expert_collection", "history_steps": 8, "num_images": 4}, root.parent)

    def test_legacy_manifest_keeps_no_history_contract(self):
        row = {"role": "worker", "episode_id": "episode-a", "timestep": 1}
        result = audit_actor_history_metadata([row], {"kind": "custom_cup_expert_collection"}, ".")
        self.assertEqual(result["history_rows"], 0)
        self.assertFalse(result["causality_audited"])


if __name__ == "__main__":
    unittest.main()
