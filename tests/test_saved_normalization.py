import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from sep.demonstrations import cup_normalization
from sep.shared_training import apply_saved_normalization


class SavedNormalizationTests(unittest.TestCase):
    def test_custom_scales_restore_under_their_own_key(self):
        runtime = SimpleNamespace(model=SimpleNamespace(norm_stats={'base': {}}), normalization_key='base')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'normalization.json'
            expected = cup_normalization()
            path.write_text(json.dumps({'cup_controller_bounds_v1': expected}))
            apply_saved_normalization(runtime, path)
        self.assertEqual(runtime.normalization_key, 'cup_controller_bounds_v1')
        self.assertEqual(runtime.model.norm_stats[runtime.normalization_key], expected)
        self.assertIn('base', runtime.model.norm_stats)

    def test_degenerate_saved_scale_is_rejected(self):
        runtime = SimpleNamespace(model=SimpleNamespace(norm_stats={}), normalization_key='base')
        stats = cup_normalization()
        stats['action']['q99'][0] = stats['action']['q01'][0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'normalization.json'
            path.write_text(json.dumps({'cup': stats}))
            with self.assertRaises(ValueError):
                apply_saved_normalization(runtime, path)
        self.assertEqual(runtime.model.norm_stats, {})
