from __future__ import annotations

from sep.checkpoint_pilot import CheckpointPilot


class FakeEnv:
    def __init__(self, obs):
        self.obs = obs
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        return self.obs, 0.0, False, {}


def transform(raw, _family):
    action = list(raw)
    action[-1] = -1.0 if action[-1] == 1.0 else 1.0
    return action


def test_lift_requires_dip_then_rise_from_running_minimum():
    pilot = CheckpointPilot("worker_only")
    assert not pilot.observe_lift(0.50)
    assert not pilot.observe_lift(0.39)
    assert not pilot.observe_lift(0.37)
    assert pilot.observe_lift(0.405)
    assert not pilot.observe_lift(0.41)  # one trigger latches worker-only mode
    assert len([e for e in pilot.events if e["type"] == "lift_trigger"]) == 1


def test_slip_is_single_injection_of_ten_negative_open_actions():
    obs = {"akita_black_bowl_1_pos": [0.0, 0.0, 0.9], "robot0_eef_pos": [0.0, 0.0, 0.8]}
    pilot = CheckpointPilot("worker_only")
    env = FakeEnv(obs)
    result = pilot.step_hook(env, obs, inject=True, action_transform=transform,
                             fresh_observation=lambda: obs, max_physical_steps=20)
    assert result[3] == 10
    assert all(action[-1] == -1.0 for action in env.actions)
    again = pilot.step_hook(env, obs, inject=True, action_transform=transform,
                            fresh_observation=lambda: obs, max_physical_steps=20)
    assert again[3] == 0
    assert len(env.actions) == 10


def test_oracle_revision_clears_queue_and_rearms_for_clean_accept():
    pilot = CheckpointPilot("oracle")
    pilot.set_initial_bowl([0.0, 0.0, 0.90])
    assert not pilot.observe_lift(1.174)
    assert not pilot.observe_lift(0.915)
    assert pilot.observe_lift(0.955)
    obs = {"akita_black_bowl_1_pos": [0.0, 0.0, 0.90], "robot0_eef_pos": [0.0, 0.0, 0.955]}
    env = FakeEnv(obs)
    revised = pilot.step_hook(env, obs, inject=False, action_transform=transform,
                              fresh_observation=lambda: obs, max_physical_steps=20)
    assert revised[1] is True
    assert revised[4] is False
    assert pilot.executor.worker_may_run
    assert pilot.lift_dip_threshold_m == 0.02
    assert pilot.observe_lift(0.955) is False
    assert pilot.observe_lift(0.970) is False
    assert pilot.observe_lift(0.915) is False
    assert pilot.observe_lift(0.955) is True

    held_obs = {"akita_black_bowl_1_pos": [0.01, 0.0, 0.93], "robot0_eef_pos": [0.0, 0.0, 0.85]}
    accepted = pilot.step_hook(env, held_obs, inject=False, action_transform=transform,
                               fresh_observation=lambda: held_obs, max_physical_steps=20)
    assert accepted[1] is False
    assert accepted[4] is True
    assert pilot.accepted
    assert not pilot.observe_lift(0.90)


def load_tests(loader, tests, pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in sorted(globals().items())
                              if name.startswith("test_") and callable(value))
