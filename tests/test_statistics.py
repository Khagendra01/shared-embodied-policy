import unittest
from sep.statistics import paired_cluster_interval


class PairedStatisticsTests(unittest.TestCase):
    def test_single_scene_cannot_claim_cluster_precision(self):
        result = paired_cluster_interval([{"unit_id": i, "cluster_id": "one-scene",
                                           "treatment": 1, "control": 0} for i in range(10)])
        self.assertIsNone(result["lower"])
        self.assertEqual(result["cluster_count"], 1)

    def test_identity_contrast_zero_with_cluster_resampling(self):
        rows = [{"unit_id": i, "cluster_id": i // 2, "treatment": i % 2,
                 "control": i % 2} for i in range(8)]
        result = paired_cluster_interval(rows)
        self.assertEqual((result["estimate"], result["lower"], result["upper"]), (0, 0, 0))

    def test_duplicate_units_rejected(self):
        row = {"unit_id": "same", "cluster_id": "a", "treatment": 1, "control": 0}
        with self.assertRaises(ValueError):
            paired_cluster_interval([row, row])
