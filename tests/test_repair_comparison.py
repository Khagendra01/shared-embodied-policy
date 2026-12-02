import copy
import unittest

from sep.repair_comparison import compare_repair_pilots


def protocol():
    return {'status': 'frozen_before_training',
            'initial_training_dir': '/results/shared-train-initial',
            'steps': 50, 'seed': 7, 'learning_rate': 1e-5,
            'role_weights': {'worker': 1, 'supervisor': 0, 'language_retention': 0},
            'training_gpu': 'A100-40GB', 'evaluation_gpu': 'A10',
            'history_steps': 8, 'camera_model': 'orbit_external_v2',
            'records': {'correction': '/data/correction/records.jsonl',
                        'demonstration': '/data/demo/records.jsonl'},
            'controls_limit': 'Historical demonstration controller differs from newly qualified correction controller.',
            'physical_evaluation': {'family': 'train', 'reset_seed': 0,
                'physical_step_cap': 500, 'terminal_settle_steps': 20,
                'required_consecutive_released_states': 5,
                'conditions': ['clean', 'recoverable_slip', 'ambiguous'],
                'modes': ['worker_only', 'oracle_checkpoint']}}


def training(arm='correction'):
    return {'checkpoint_path': '/cache/base-checkpoint',
            'initial_training_dir': '/results/shared-train-initial',
            'artifact_path': f'/results/{arm}-training',
            'records_path': protocol()['records'][arm],
            'steps': 50, 'seed': 7, 'learning_rate': 1e-5, 'num_images': 4,
            'role_weights_override': {'worker': 1, 'supervisor': 0, 'language_retention': 0},
            'role_weights_per_update': {'worker': 1., 'supervisor': 0., 'language_retention': 0.},
            'gpu_name': 'NVIDIA A100-SXM4-40GB'}


def pilot(successes=None, *, valid_slip=True):
    successes = successes or {}
    episodes = []
    for mode in ('worker_only', 'oracle_checkpoint'):
        for condition in ('clean', 'recoverable_slip', 'ambiguous'):
            episode = {'family': 'train', 'seed': 0, 'camera_model': 'orbit_external_v2',
                'actor_history_steps': 8, 'num_images': 4, 'mode': mode,
                'condition': condition, 'success': successes.get((mode, condition), False),
                'physical_steps': 500,
                'training_dir': '/results/correction-training',
                'initial_actor_proprio_sha256': f'hash-{mode}-{condition}'}
            if episode['success']:
                episode['terminal_verification'] = {'success': True, 'steps': 20}
            if condition == 'recoverable_slip':
                episode.update(condition_valid=True, fault_valid=valid_slip,
                    recovery_success=False, fault_evaluator_labels={
                        'held_before': True, 'held_after': False, 'fault_valid': valid_slip})
            episodes.append(episode)
    return {'camera_model': 'orbit_external_v2', 'actor_history_steps': 8,
            'gpu_name': 'NVIDIA A10', 'training_dir': '/results/correction-training',
            'episodes': episodes}


def inputs():
    c_pilot = pilot({('worker_only', 'clean'): True,
                     ('oracle_checkpoint', 'recoverable_slip'): True})
    d_pilot = copy.deepcopy(c_pilot)
    d_pilot['training_dir'] = '/results/demonstration-training'
    for episode in d_pilot['episodes']:
        episode['training_dir'] = d_pilot['training_dir']
    for episode in d_pilot['episodes']:
        episode['initial_actor_proprio_sha256'] = 'hash-' + episode['mode'] + '-' + episode['condition']
    # Reassign identical source reset hashes across the two trained arms.
    for c, d in zip(c_pilot['episodes'], d_pilot['episodes']):
        d['initial_actor_proprio_sha256'] = c['initial_actor_proprio_sha256']
    return (training('correction'), training('demonstration'), c_pilot, d_pilot,
            {'passed': True}, {'passed': True}, protocol())


class RepairComparisonTests(unittest.TestCase):
    def test_valid_matrix_is_descriptive_and_reports_each_arm_mode(self):
        result = compare_repair_pilots(*inputs())
        self.assertTrue(result['design_validated'])
        self.assertTrue(result['contrast_qualified_for_physical_slip'])
        counts = result['evaluation']['success_counts_by_mode']
        self.assertEqual(counts['correction']['worker_only']['successes'], 1)
        self.assertEqual(counts['demonstration']['oracle_checkpoint']['successes'], 1)
        self.assertEqual(len(result['evaluation']['paired_condition_outcomes']), 3)
        self.assertIn('No confidence intervals', ' '.join(result['limitations']))
        self.assertIn('differs', result['limitations'][0])
        self.assertIn('not asserted', result['training']['model_identity_note'])

    def test_mismatched_reset_mode_hash_and_audit_are_rejected(self):
        args = list(inputs())
        args[3]['episodes'][0]['seed'] = 4
        with self.assertRaisesRegex(ValueError, 'reset seed'):
            compare_repair_pilots(*args)

        args = list(inputs())
        args[3]['episodes'].pop()
        with self.assertRaisesRegex(ValueError, 'six planned'):
            compare_repair_pilots(*args)

        args = list(inputs())
        args[3]['episodes'][0]['initial_actor_proprio_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'hashes'):
            compare_repair_pilots(*args)

        args = list(inputs())
        args[4] = {'passed': False}
        with self.assertRaisesRegex(ValueError, 'audit failed'):
            compare_repair_pilots(*args)

        args = list(inputs())
        args[2]['gpu_name'] = 'NVIDIA A100-SXM4-40GB'
        with self.assertRaisesRegex(ValueError, 'A10'):
            compare_repair_pilots(*args)

    def test_invalid_physical_slip_keeps_outcomes_but_unqualifies_recovery_contrast(self):
        args = list(inputs())
        args[2] = pilot(valid_slip=False)
        args[3] = copy.deepcopy(args[2])
        args[3]['training_dir'] = '/results/demonstration-training'
        for c, d in zip(args[2]['episodes'], args[3]['episodes']):
            d['training_dir'] = args[3]['training_dir']
            c['initial_actor_proprio_sha256'] = d['initial_actor_proprio_sha256'] = (
                f"{c['mode']}-{c['condition']}")
        result = compare_repair_pilots(*args)
        self.assertFalse(result['contrast_qualified_for_physical_slip'])
        self.assertEqual(len(result['qualification_reasons']), 4)


if __name__ == '__main__':
    unittest.main()
