import copy
import json
import unittest
from pathlib import Path

from sep.qwen_foundation import (MODEL_ID, MODEL_REVISION,
                                 validate_model_provenance)


class TransferFoundationLockTests(unittest.TestCase):
    def test_existing_two_b_lock_remains_default_compatible(self):
        lock = json.loads(Path('configs/transfer_foundation.lock.json').read_text())
        self.assertEqual(validate_model_provenance(lock)['model_id'], MODEL_ID)
        self.assertEqual(lock['revision'], MODEL_REVISION)

    def test_pinned_four_b_lock_validates_identity_and_architecture(self):
        lock = json.loads(Path('configs/transfer_foundation_4b.lock.json').read_text())
        validated = validate_model_provenance(lock)
        self.assertEqual(validated['model_id'], 'Qwen/Qwen3-VL-4B-Instruct')
        self.assertEqual(validated['revision'], 'ebb281ec70b05090aa6165b016eac8ec08e71b17')
        self.assertEqual(validated['model_config']['text_layers'], 36)

    def test_lock_rejects_mutable_or_ineligible_identity_and_config(self):
        valid = json.loads(Path('configs/transfer_foundation_4b.lock.json').read_text())
        for mutation, message in (({'revision': 'main'}, 'immutable'),
                                  ({'gated': True}, 'public Apache-2.0'),
                                  ({'license': 'other'}, 'public Apache-2.0'),
                                  ({'model_config': {**valid['model_config'], 'text_layers': 32}},
                                   'config metadata')):
            lock = copy.deepcopy(valid)
            lock.update(mutation)
            with self.assertRaisesRegex(ValueError, message):
                validate_model_provenance(lock)


if __name__ == '__main__':
    unittest.main()
