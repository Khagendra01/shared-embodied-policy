import unittest

from sep.correction_records import (_compose_dataset_rows,
                                    _validate_qualification)


def row(episode, timestep, split, role, label):
    return {'episode_id': episode, 'timestep': timestep, 'split': split,
            'role': role, 'label': label}


class CorrectionRecordSelectionTests(unittest.TestCase):
    def test_matched_anchor_and_disjoint_demo_control_selection(self):
        base = [row(f'train-{index}', index, 'train', 'worker', index % 2)
                for index in range(12)]
        base += [row('train-supervisor', 0, 'train', 'supervisor', 'ACCEPT'),
                 row('dev-worker', 0, 'dev', 'worker', 0),
                 row('test-worker', 0, 'test', 'worker', 1)]
        teacher = [row(f'teacher-{index}', 100 + index, 'train', 'worker', None)
                   for index in range(3)]
        correction, demonstration, anchors = _compose_dataset_rows(base, teacher, 3, 7)
        correction_workers = [r for r in correction if r['split'] == 'train' and r['role'] == 'worker']
        demonstration_workers = [r for r in demonstration if r['split'] == 'train' and r['role'] == 'worker']
        self.assertEqual(len(correction_workers), 6)
        self.assertEqual(len(demonstration_workers), 6)
        self.assertEqual(len(anchors), 3)
        anchor_ids = {r['episode_id'] for r in anchors}
        correction_ids = {r['episode_id'] for r in correction_workers}
        demonstration_ids = {r['episode_id'] for r in demonstration_workers}
        self.assertTrue(anchor_ids <= correction_ids)
        self.assertTrue(anchor_ids <= demonstration_ids)
        self.assertEqual(correction_ids & demonstration_ids, anchor_ids)
        self.assertEqual(len(correction_ids - anchor_ids), 3)  # teacher additions
        self.assertEqual(len(demonstration_ids - anchor_ids), 3)  # disjoint demos
        for dataset in (correction, demonstration):
            self.assertEqual([r for r in dataset if r['split'] == 'dev'],
                             [r for r in base if r['split'] == 'dev'])
            self.assertEqual([r for r in dataset if r['split'] == 'test'],
                             [r for r in base if r['split'] == 'test'])
            self.assertIn(base[-3], dataset)  # all train non-worker rows retained

    def test_selection_is_label_blind_deterministic_and_requires_double_pool(self):
        workers = [row(f'e{index}', index, 'train', 'worker', index % 2)
                   for index in range(10)]
        teacher = [row('teacher', 100, 'train', 'worker', None)]
        first = _compose_dataset_rows(workers, teacher, 1, 7)
        relabeled = [dict(item, label='opposite') for item in workers]
        second = _compose_dataset_rows(relabeled, teacher, 1, 7)
        self.assertEqual([r['episode_id'] for r in first[2]],
                         [r['episode_id'] for r in second[2]])
        with self.assertRaisesRegex(ValueError, 'twice the teacher count'):
            _compose_dataset_rows(workers[:1], teacher, 1, 7)

    def test_qualification_gate_rejects_failure_and_policy_teacher(self):
        report = {'result': {'success': True}, 'teacher_state_access': 'evaluator_only',
                  'source_initial_proprio_matches': True,
                  'source_fault': {'fault_valid': True, 'teleport': False,
                                   'held_before': True, 'held_after': False},
                  'no_reset_at_takeover': True, 'no_new_fault_at_takeover': True}
        self.assertEqual(_validate_qualification(report), report['source_fault'])
        for changes, message in (({'result': {'success': False}}, 'success=true'),
                                 ({'teacher_state_access': 'actor_only_current_cameras_proprio_task'},
                                  'evaluator-only')):
            invalid = {**report, **changes}
            with self.assertRaisesRegex(ValueError, message):
                _validate_qualification(invalid)


if __name__ == '__main__':
    unittest.main()
