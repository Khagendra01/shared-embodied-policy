import unittest
from types import SimpleNamespace

from sep.cup_correction import continue_oracle, move_cup_to


class FakeFrame:
    def __getitem__(self, key):
        return self

    def copy(self):
        return self


class FakeBase:
    def __init__(self, success=False, contact=False):
        self.success = success
        self.sim = type('Sim', (), {})()
        self.sim.data = type('Data', (), {'contact': [SimpleNamespace(geom1=1, geom2=2)] if contact else [],
                                          'ncon': 1 if contact else 0})()
        self.sim.model = type('Model', (), {})()
        self.sim.model.geom_id2name = lambda index: ('gripper0_finger', 'red_coffee_mug_1_g0')[index - 1]

    def _check_success(self):
        return self.success


class FakeEnv:
    def __init__(self, *, start=440, held=True, success=True, contact=False):
        self.steps = start
        self._rollout_max_steps = 500
        self._done = False
        self._initial_cup_z = 0.0
        self.held = held
        self.reset_calls = 0
        self._base = FakeBase(success, contact)
        self.tray = [0.1, 0.2, 0.3]
        self.cup = [-0.1, 0.0, 0.0]
        self.last_obs = self._observation()

    def _observation(self):
        return {'agentview_image': FakeFrame(), 'robot0_gripper_qpos': [0.04, -0.04]}

    def reset(self, *args, **kwargs):
        self.reset_calls += 1
        raise AssertionError('continuation must never reset')

    def _actor_observation(self):
        return self.last_obs

    def _base_env(self):
        return self._base

    def _position(self, name):
        return list(self.tray if name == 'wooden_tray_1' else self.cup)

    def _is_held(self):
        return self.held

    def step(self, action):
        if self.steps >= self._rollout_max_steps:
            raise RuntimeError('step cap')
        self.steps += 1
        self.last_obs = self._observation()
        return self.last_obs, 0., False, {}

    def _transition(self, action, phase, source='expert', transitions=None, callback=None):
        row = {'step': self.steps, 'obs': self._actor_observation(),
               'action': list(action), 'action_source': source, 'phase': phase}
        if transitions is not None:
            transitions.append(row)
        if callback is not None:
            callback(row)
        self.step(action)
        return row

    def _move_to(self, target, phase, transitions, frames, callback, *, grip):
        self._transition([0., 0., 0., 0., 0., 0., grip], phase,
                         transitions=transitions, callback=callback)
        return True

    def _hold(self, grip, n, phase, transitions, frames, callback):
        for _ in range(n):
            if self.steps >= self._rollout_max_steps:
                break
            self._transition([0., 0., 0., 0., 0., 0., grip], phase,
                             transitions=transitions, callback=callback)

    def _pickup(self, transitions, frames, callback, **kwargs):
        self.held = True
        return True


class CupCorrectionTests(unittest.TestCase):
    def test_continues_live_state_and_counts_terminal_settle_in_total_budget(self):
        env = FakeEnv(start=440, held=True, success=True)
        callback_rows = []
        result = continue_oracle(env, callback=callback_rows.append, max_steps=500)
        self.assertEqual(env.reset_calls, 0)
        self.assertEqual(result['start_step'], 440)
        self.assertEqual(result['steps'], 480)  # 2 moves + 18 release + 20 verification
        self.assertEqual(result['steps'], env.steps)
        self.assertTrue(result['success'])
        self.assertEqual(result['terminal_verification']['steps'], 20)
        self.assertEqual(len(callback_rows), len(result['transitions']))
        self.assertTrue(all(row['action_source'] == 'expert' for row in callback_rows))
        self.assertFalse(result['provenance']['evaluator_geometry_used_for_policy_input'])
        self.assertNotIn('obs', result['terminal_verification'])

    def test_cap_and_released_goal_predicates_prevent_invalid_success(self):
        capped = FakeEnv(start=498, held=True, success=True)
        result = continue_oracle(capped)
        self.assertEqual(capped.reset_calls, 0)
        self.assertEqual(capped.steps, 500)
        self.assertFalse(result['success'])
        self.assertEqual(result['terminal_verification']['reason'],
                         'terminal_verification_budget_exhausted')

        touching = FakeEnv(start=440, held=True, success=True, contact=True)
        result = continue_oracle(touching)
        self.assertEqual(touching.steps, 480)
        self.assertFalse(result['success'])

    def test_position_only_scope_restores_helper_on_success_and_failure(self):
        env = FakeEnv(start=440, held=True, success=True)
        original = lambda: [.1, .2, .3]
        env._orientation_command = original
        result = continue_oracle(env, position_only_motion=True)
        self.assertTrue(result['success'])
        self.assertTrue(result['provenance']['position_only_motion'])
        self.assertIs(env._orientation_command, original)
        def fail_move(*args, **kwargs):
            self.assertEqual(env._orientation_command(), [0., 0., 0.])
            raise RuntimeError('move failure')
        env = FakeEnv(start=40, held=True, success=False)
        env._orientation_command = original
        env._move_to = fail_move
        with self.assertRaisesRegex(RuntimeError, 'move failure'):
            continue_oracle(env, position_only_motion=True)
        self.assertIs(env._orientation_command, original)

    def test_object_feedback_requires_object_motion_and_respects_cap(self):
        env = FakeEnv(start=490, held=True, success=False)
        env._scale = [.05] * 3
        env._orientation_command = lambda: [0.] * 3
        transitions, frames = [], []
        self.assertFalse(move_cup_to(env, [.2, .2, .2], 'feedback', transitions, frames, None))
        self.assertEqual(env.steps, 500)
        self.assertEqual(len(transitions), 10)
        self.assertTrue(all(row['action'][-1] == 1. for row in transitions))

        env = FakeEnv(start=40, held=True, success=False)
        env._scale = [.05] * 3
        env._orientation_command = lambda: [0.] * 3
        original_step = env.step
        def move_object(action):
            env.cup = [value + .05 * action[i] for i, value in enumerate(env.cup)]
            return original_step(action)
        env.step = move_object
        self.assertTrue(move_cup_to(env, [.1, .1, .2], 'feedback', [], [], None))
        self.assertLess(env.steps, 500)
        # The elevated-lift heuristic is not a valid hold test while lowering
        # a grasped mug onto a low tray; object motion and final verification remain required.
        env.held = False
        self.assertTrue(move_cup_to(env, [.1, .1, .05], 'place', [], [], None,
                                    require_elevated_hold=False))

    def test_timeout_does_not_drop_a_mug_that_meets_held_check(self):
        env = FakeEnv(start=40, held=False, success=True)
        def held_but_timeout(*args, **kwargs):
            env.held = True
            return False
        env._pickup = held_but_timeout
        result = continue_oracle(env, accept_held_after_timeout=True)
        self.assertTrue(result['success'])
        event = result['events'][0]
        self.assertFalse(event['helper_held'])
        self.assertTrue(event['observed_held'])
        self.assertFalse(any(row['phase'] == 'correction_failed_grasp_open'
                             for row in result['transitions']))
        self.assertEqual(result['terminal_verification']['steps'], 20)

    def test_regrasp_failure_cannot_report_success_from_predicate_alone(self):
        env = FakeEnv(start=450, held=False, success=True)
        env._pickup = lambda *args, **kwargs: False
        result = continue_oracle(env)
        self.assertEqual(env.reset_calls, 0)
        self.assertFalse(result['success'])
        self.assertEqual([event['attempt'] for event in result['events']], [1, 2, 3])
        self.assertLessEqual(env.steps, 500)


if __name__ == '__main__':
    unittest.main()
