import tempfile
import unittest
from pathlib import Path

from sep.actor_history import ACTOR_HISTORY_VERSION
from sep.collection_audit import audit_actor_history_metadata


def replay_row(root, *, timestep=40000, physical_step=40, offset=8,
               history_timestep=None):
    prefix = f'{timestep:08d}'
    history_prefix = f'{timestep if history_timestep is None else history_timestep:08d}'
    current = root / f'{prefix}-image.png'
    wrist = root / f'{prefix}-wrist.png'
    past = root / f'{history_prefix}-history-0.png'
    past_wrist = root / f'{history_prefix}-history-1.png'
    return {
        'episode_id': 'replay-episode', 'role': 'supervisor', 'timestep': timestep,
        'physical_step': physical_step, 'source': 'on_policy_worker_only_physical_replay',
        'image_path': str(current), 'wrist_image_path': str(wrist),
        'actor_history': {
            'version': ACTOR_HISTORY_VERSION, 'physical_steps_ago': offset,
            'image_path': str(past), 'wrist_image_path': str(past_wrist),
            'proprio': [0.0] * 8,
            'recent_controller_actions': [[0.1] * 7 for _ in range(offset)],
        },
    }


class ReplayHistoryAuditTests(unittest.TestCase):
    def manifest(self):
        return {'kind': 'custom_cup_expert_collection', 'history_steps': 8,
                'num_images': 4, 'on_policy_supervisor_replay': {'ready_for_training': True}}

    def test_replay_history_audits_encoded_timestep_and_saved_names(self):
        with tempfile.TemporaryDirectory() as temp:
            row = replay_row(Path(temp) / 'episode')
            result = audit_actor_history_metadata([row], self.manifest(), temp)
            self.assertTrue(result['causality_audited'])
            self.assertEqual(result['history_rows'], 1)
            self.assertEqual(result['history_actions'], 8)

    def test_rejects_future_or_mismatched_replay_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'episode'
            future_window = replay_row(root, timestep=4000, physical_step=4, offset=8)
            with self.assertRaisesRegex(ValueError, 'offset is not causal'):
                audit_actor_history_metadata([future_window], self.manifest(), temp)

            wrong_timestep = replay_row(root, timestep=40001, physical_step=40,
                                        history_timestep=40000)
            with self.assertRaisesRegex(ValueError, 'filenames do not match'):
                audit_actor_history_metadata([wrong_timestep], self.manifest(), temp)


if __name__ == '__main__':
    unittest.main()
