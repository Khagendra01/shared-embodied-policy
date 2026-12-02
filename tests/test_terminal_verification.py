import unittest
from types import SimpleNamespace
from sep.terminal_verification import verify_terminal_placement


class Frame:
    def __getitem__(self, index):
        return self
    def copy(self):
        return self


class Env:
    def __init__(self, falls_after=None, contact_after=None):
        self.steps = 0
        self.falls_after = falls_after
        self.contact_after = contact_after
        self.sim = SimpleNamespace(
            model=SimpleNamespace(geom_id2name=lambda index: ['gripper0_finger_collision', 'red_coffee_mug_1_g0'][index]),
            data=SimpleNamespace(contact=[], ncon=0))
    def _base_env(self):
        return self
    def _check_success(self):
        return self.falls_after is None or self.steps < self.falls_after
    def step(self, action):
        self.steps += 1
        if self.contact_after is not None and self.steps >= self.contact_after:
            self.sim.data.contact = [SimpleNamespace(geom1=0, geom2=1)]
            self.sim.data.ncon = 1
        return {'robot0_gripper_qpos': [.04, -.04], 'agentview_image': Frame()}, 0., False, {}


class TerminalVerificationTests(unittest.TestCase):
    def test_released_goal_must_complete_full_settling_interval(self):
        env = Env()
        report = verify_terminal_placement(env, {}, [], 500)
        self.assertTrue(report['success'])
        self.assertEqual(report['steps'], 20)
        self.assertEqual(env.steps, 20)

    def test_transient_goal_that_falls_out_is_rejected(self):
        report = verify_terminal_placement(Env(falls_after=16), {}, [], 500)
        self.assertFalse(report['success'])
        self.assertEqual(report['reason'], 'released_goal_not_stable')

    def test_object_still_touching_gripper_is_rejected(self):
        report = verify_terminal_placement(Env(contact_after=16), {}, [], 500)
        self.assertFalse(report['success'])
        self.assertTrue(report['trace'][-1]['gripper_mug_contact'])

    def test_settling_counts_against_physical_budget(self):
        report = verify_terminal_placement(Env(), {}, [], 17)
        self.assertFalse(report['success'])
        self.assertEqual(report['steps'], 17)
        self.assertEqual(report['reason'], 'terminal_verification_budget_exhausted')
