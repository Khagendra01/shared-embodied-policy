import unittest
from sep.transfer_training import calibration_prompt, _choice_summary


class TransferPromptTests(unittest.TestCase):
    def test_prompt_excludes_evaluator_and_transition_targets(self):
        actor = {
            'instruction': 'Infer displacement.',
            'images': ['first.png', 'second.png'],
            'targets': {'command_m': [9876, 5432]},
            'evaluator_only': {'answer': 'SECRET'},
            'calibration_observations': [{
                'command_numeric_device_axes_m': {'x': .035, 'y': 0.},
                'eef_before_position_robot_base_xy_m': [0., 0.],
                'eef_after_position_robot_base_xy_m': [.035, 0.],
                'eef_before_pixel_xy': [12., 13.],
                'eef_after_pixel_xy': [15., 13.],
                'device_sign_mapping': 'SECRET',
            }],
        }
        prompt = calibration_prompt(actor)
        self.assertNotIn('SECRET', prompt)
        self.assertNotIn('9876', prompt)
        self.assertNotIn('first.png', prompt)
        self.assertIn('eef_after_pixel_xy', prompt)
        self.assertIn('command_numeric_device_axes_m', prompt)


class ChoiceDiagnosticTests(unittest.TestCase):
    def test_choice_summary_reports_accuracy_without_mutating_rows(self):
        rows = [{'answer': 'A', 'target': 'A', 'correct': True},
                {'answer': 'B', 'target': 'A', 'correct': False}]
        result = _choice_summary(rows)
        self.assertEqual(set(result), {'accuracy', 'examples', 'rows'})
        self.assertEqual(result['examples'], 2)
        self.assertEqual(result['accuracy'], 0.5)
        self.assertIs(result['rows'], rows)

    def test_empty_choice_summary_is_well_defined(self):
        self.assertEqual(_choice_summary([]), {'accuracy': None, 'examples': 0, 'rows': []})


if __name__ == '__main__':
    unittest.main()
