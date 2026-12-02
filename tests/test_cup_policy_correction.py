import contextlib
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from sep.cup_policy_correction import continue_policy
from sep.demonstrations import cup_normalization


class FakeBase:
    def __init__(self, success):
        self.success = success
        self.sim = types.SimpleNamespace(
            data=types.SimpleNamespace(contact=[], ncon=0),
            model=types.SimpleNamespace(geom_id2name=lambda _index: ''))

    def _check_success(self):
        return self.success


class FakeEnv:
    def __init__(self, start, success):
        self.steps = start
        self._rollout_max_steps = 500
        self._done = False
        self.spec = {'task_language': 'Pick up the red coffee mug and place it on the wooden tray.'}
        self._base = FakeBase(success)
        self.reset_calls = 0
        self.actions = []
        self.obs = self._observation(opened=False)

    @staticmethod
    def _observation(opened):
        return {'agentview_image': np.zeros((8, 8, 3), dtype=np.uint8),
                'robot0_eye_in_hand_image': np.ones((8, 8, 3), dtype=np.uint8),
                'robot0_eef_pos': np.array([.1, .2, .3]),
                'robot0_eef_quat': np.array([1., 0., 0., 0.]),
                'robot0_gripper_qpos': np.array([.04, -.04]) if opened else np.array([0., 0.])}

    def reset(self, *args, **kwargs):
        self.reset_calls += 1
        raise AssertionError('policy continuation must never reset')

    def _actor_observation(self):
        return self.obs

    def _base_env(self):
        return self._base

    def step(self, action):
        if self.steps >= self._rollout_max_steps:
            raise RuntimeError('absolute step cap exceeded')
        self.steps += 1
        self.actions.append(list(action))
        self.obs = self._observation(opened=action[-1] < 0)
        return self.obs, 0., False, {}


class FakeChunk:
    def __init__(self, array):
        self.array = array

    def numpy(self):
        return self.array


class CupPolicyCorrectionTests(unittest.TestCase):
    def setup_modules(self, chunk):
        captured = []
        torch = types.ModuleType('torch')
        torch.inference_mode = contextlib.nullcontext
        image_class = types.SimpleNamespace(
            fromarray=lambda array: types.SimpleNamespace(convert=lambda _mode: array))
        pil = types.ModuleType('PIL')
        pil.Image = image_class
        shared = types.ModuleType('sep.shared_training')
        def predict(runtime, image, proprio, instruction, wrist):
            captured.append((image, list(proprio), instruction, wrist))
            return FakeChunk(chunk)
        shared.predict_worker = predict
        openvla = types.ModuleType('experiments.robot.openvla_utils')
        openvla.resize_image_for_policy = lambda frame, size: frame
        libero = types.ModuleType('experiments.robot.libero.libero_utils')
        libero.quat2axisangle = lambda _quat: np.zeros(3)
        parent_experiments = types.ModuleType('experiments')
        parent_experiments.__path__ = []
        robot = types.ModuleType('experiments.robot')
        robot.__path__ = []
        libero_parent = types.ModuleType('experiments.robot.libero')
        libero_parent.__path__ = []
        modules = {'torch': torch, 'PIL': pil, 'experiments': parent_experiments,
                   'experiments.robot': robot,
                   'experiments.robot.openvla_utils': openvla,
                   'experiments.robot.libero': libero_parent,
                   'experiments.robot.libero.libero_utils': libero,
                   'sep.shared_training': shared}
        return modules, captured

    @staticmethod
    def runtime():
        return types.SimpleNamespace(num_images=2, normalization_key='cup',
            model=types.SimpleNamespace(norm_stats={'cup': {'action': cup_normalization()['action']}}))

    def test_continues_actor_inputs_without_reset_and_verifies_open_goal(self):
        chunk = np.zeros((8, 7), dtype=float)
        chunk[:, -1] = 1.  # normalized open maps to the simulator's -1 command
        env = FakeEnv(start=40, success=True)
        env._done = True  # wrapper done does not replace release/verification criteria
        modules, captured = self.setup_modules(chunk)
        with patch.dict(sys.modules, modules):
            result = continue_policy(env, self.runtime(), max_steps=100)
        self.assertEqual(env.reset_calls, 0)
        self.assertTrue(env._done)
        self.assertEqual(env.steps, 61)  # one policy action, then 20 verification actions
        self.assertTrue(result['success'])
        self.assertEqual(result['terminal_verification']['steps'], 20)
        self.assertEqual(result['transitions'][0]['action'][-1], -1.)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][2], env.spec['task_language'])
        self.assertEqual(len(captured[0][1]), 8)
        self.assertEqual(result['provenance']['model_inputs'], [
            'current external image', 'current wrist image', 'current proprioception',
            'original task instruction'])
        self.assertNotIn('obs', result['terminal_verification'])

    def test_absolute_500_cap_and_bddl_without_open_gripper_do_not_claim_success(self):
        chunk = np.zeros((8, 7), dtype=float)  # normalized close => simulator +1
        env = FakeEnv(start=498, success=True)
        modules, _ = self.setup_modules(chunk)
        with patch.dict(sys.modules, modules):
            result = continue_policy(env, self.runtime(), max_steps=500)
        self.assertEqual(env.reset_calls, 0)
        self.assertEqual(env.steps, 500)
        self.assertEqual(len(result['transitions']), 2)
        self.assertFalse(result['success'])
        self.assertIsNone(result['terminal_verification'])


if __name__ == '__main__':
    unittest.main()
