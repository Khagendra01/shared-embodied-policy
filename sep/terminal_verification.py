"""Evaluate released placement after a passive physical settling interval."""


def released_goal_state(env, obs) -> dict:
    sim = env._base_env().sim
    contact = False
    for pair in sim.data.contact[:sim.data.ncon]:
        names = [sim.model.geom_id2name(int(pair.geom1)) or '',
                 sim.model.geom_id2name(int(pair.geom2)) or '']
        if any(name.startswith('gripper0_') for name in names) and any(
                name.startswith('red_coffee_mug_1_') for name in names):
            contact = True
            break
    qpos = obs['robot0_gripper_qpos']
    return {'bddl_success': bool(env._base_env()._check_success()),
            'gripper_open': bool(float(qpos[0]) > .03 and float(qpos[1]) < -.03),
            'gripper_mug_contact': contact}


def verify_terminal_placement(env, obs, frames, max_steps: int,
                              settle_steps: int = 20, required_consecutive: int = 5) -> dict:
    """No learned actions during verification; all steps count toward the cap."""
    consecutive = 0
    trace = []
    action = [0., 0., 0., 0., 0., 0., -1.]
    for _ in range(settle_steps):
        if env.steps >= max_steps:
            break
        step = env.steps
        obs, *_ = env.step(action)
        frames.append(obs['agentview_image'][::-1, ::-1].copy())
        state = released_goal_state(env, obs)
        qualified = state['bddl_success'] and state['gripper_open'] and not state['gripper_mug_contact']
        consecutive = consecutive + 1 if qualified else 0
        trace.append({'step': step, 'executed_action': action[:],
                      'action_source': 'terminal_verification', **state})
    complete = len(trace) == settle_steps
    success = bool(complete and consecutive >= required_consecutive)
    return {'success': success, 'obs': obs, 'trace': trace, 'steps': len(trace),
            'reason': 'stable_released_goal' if success else
                      'terminal_verification_budget_exhausted' if not complete else 'released_goal_not_stable'}
