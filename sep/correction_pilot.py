"""Qualify privileged motor corrections at an actual worker's post-slip state."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def post_fault_prefix(trace: list[dict]) -> tuple[list[dict], dict]:
    """Select the first logged valid physical slip, including its settling actions."""
    actions = []
    for event in trace:
        if event.get('type') == 'physical_transition':
            if event.get('step') != len(actions) + 1:
                raise ValueError('Nonsequential saved physical actions')
            actions.append(event)
        if event.get('type') == 'physical_fault_injection':
            if (event.get('fault_valid') is not True or event.get('teleport') is not False or
                    event.get('held_before') is not True or event.get('held_after') is not False):
                raise ValueError('Source fault must be a valid physical drop')
            if event.get('step') != len(actions) or len(actions) > 480:
                raise ValueError('Fault timestamp/budget mismatch')
            return actions, event
    raise ValueError('No valid physical slip in trace')


def qualify_correction(pilot_dir: str, output_dir: str, *, grasp_tolerance: float = .055, orientation_reference: str = "reset", continuation=None, teacher_identity: dict | None = None, accept_held_after_timeout: bool = False, object_feedback_transport: bool = False, diagnostics_only: bool = False, position_only_motion: bool = False) -> dict:
    import numpy as np
    from scipy.spatial.transform import Rotation
    from experiments.robot.libero.libero_utils import quat2axisangle
    from sep.cup_env import CupToTrayEnv
    from sep.cup_correction import continue_oracle

    if orientation_reference not in {"reset", "takeover"}:
        raise ValueError("orientation_reference must be reset or takeover")
    root = Path(pilot_dir)
    pilot = json.loads((root / 'report.json').read_text())
    audit = json.loads((root / 'artifact-audit.json').read_text())
    if not audit.get('passed'):
        raise ValueError('Source physical artifact audit must pass')
    selected = [ep for ep in pilot['episodes'] if ep['mode'] == 'worker_only' and
                ep['family'] == 'train' and ep['condition'] == 'recoverable_slip']
    if len(selected) != 1:
        raise ValueError('Select exactly one training worker slip episode')
    episode = selected[0]
    trace_path = Path(episode['trace_path'])
    trace_bytes = trace_path.read_bytes()
    prefix, fault = post_fault_prefix([json.loads(line) for line in trace_bytes.splitlines() if line.strip()])
    env = CupToTrayEnv('train', int(episode['seed']), 'recoverable_slip', resolution=256,
                       camera_model=episode.get('camera_model', pilot.get('camera_model', 'pan_both_v1')))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        obs = env.reset(seed=int(episode['seed']), condition='recoverable_slip')
        # Match the expert's reset-relative orientation, not an extra rotation of the worker's current wrist.
        initial_rotation = Rotation.from_quat(obs['robot0_eef_quat'])
        desired_rotation = (Rotation.from_rotvec([0., 0., np.pi / 2]) * initial_rotation).as_matrix()
        initial_hash = None
        for event in prefix:
            obs, *_ = env.step(event['executed_action'])
            if env.steps == 30:
                env._initial_cup_z = float(env._position('red_coffee_mug_1')[2])
                proprio = np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']),
                                          obs['robot0_gripper_qpos']]).astype(float).tolist()
                initial_hash = hashlib.sha256(json.dumps(proprio, separators=(',', ':')).encode()).hexdigest()
        if initial_hash != episode['initial_actor_proprio_sha256']:
            (out / 'replay-gate-failure.json').write_text(json.dumps({
                'expected_initial_proprio_sha256': episode['initial_actor_proprio_sha256'],
                'actual_initial_proprio_sha256': initial_hash, 'actual_initial_proprio': proprio,
                'teacher_invoked': False}, indent=2) + '\n')
            raise ValueError('Replayed initial actor proprio differs from source pilot')
        if env._is_held():
            raise ValueError('Replayed fault did not drop the mug')
        env._desired_eef_rotation = (desired_rotation if orientation_reference == "reset" else
                                      Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix())
        sim = env._base_env().sim
        sites = {}
        for site_id in range(sim.model.nsite):
            name = sim.model.site_id2name(site_id) or ''
            if name.startswith(('red_coffee_mug_1', 'wooden_tray_1')):
                sites[name] = [float(value) for value in sim.data.site_xpos[site_id]]
        (out / 'takeover-geometry.json').write_text(json.dumps({
            'access': 'evaluator_only_diagnostic', 'sites_world_m': sites,
            'cup_root_position_world_m': env._position('red_coffee_mug_1'),
            'tray_root_position_world_m': env._position('wooden_tray_1'),
            'robot_joint_positions': [float(v) for v in env._raw_obs.get('robot0_joint_pos', [])],
        }, indent=2) + '\n')
        if diagnostics_only:
            joints = {}
            for joint_id in range(sim.model.njnt):
                name = sim.model.joint_id2name(joint_id) or ''
                if name.startswith('robot0_'):
                    address = int(sim.model.jnt_qposadr[joint_id])
                    joints[name] = {'qpos': float(sim.data.qpos[address]),
                                    'range': [float(value) for value in sim.model.jnt_range[joint_id]]}
            report = {'kind': 'worker_fault_geometry_diagnostic',
                      'source_initial_proprio_matches': True, 'source_fault': fault,
                      'sites': sites, 'joints': joints,
                      'eef_position': [float(value) for value in obs['robot0_eef_pos']],
                      'eef_quaternion': [float(value) for value in obs['robot0_eef_quat']],
                      'training_records_created': False, 'artifact_path': str(out)}
            (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            return report
        geometry = {}
        def record_geometry(row):
            actor = row['obs']
            geometry[row['step']] = {
                'cup_position_world_m': env._position('red_coffee_mug_1'),
                'cup_quaternion_evaluator_only': [float(v) for v in env._raw_obs.get('red_coffee_mug_1_quat', [])],
                'eef_position_world_m': [float(v) for v in actor['robot0_eef_pos']],
                'eef_quaternion': [float(v) for v in actor['robot0_eef_quat']],
                'orientation_command': env._orientation_command(),
                'access': 'evaluator_only_diagnostic',
            }
        result = (continuation(env, max_steps=500) if continuation else
                  continue_oracle(env, callback=record_geometry, max_steps=500,
                                  grasp_tolerance=grasp_tolerance, accept_held_after_timeout=accept_held_after_timeout,
                                  object_feedback_transport=object_feedback_transport,
                                  position_only_motion=position_only_motion))
        # Save a simulator-only qualification first. No imitation records are admitted here.
        transitions = result.pop('transitions', [])
        frames = result.pop('frames', [])
        import imageio.v2 as video
        if frames:
            with video.get_writer(str(out / 'correction.mp4'), fps=20) as writer:
                for frame in frames:
                    writer.append_data(frame)
        if [row['step'] for row in transitions] != list(range(len(prefix), len(prefix) + len(transitions))):
            raise ValueError('Teacher correction action sequence is not physically contiguous')
        terminal_steps = (result.get('terminal_verification') or {}).get('steps', 0)
        if len(transitions) + terminal_steps != result['steps_used']:
            raise ValueError('Teacher correction accounting omits physical actions')
        actions = [{k: row[k] for k in ('step', 'action', 'action_source', 'phase') if k in row}
                   for row in transitions]
        for row in actions:
            if row['step'] in geometry:
                row['evaluator_state'] = geometry[row['step']]
        (out / 'teacher-actions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in actions))
        report = {'kind': 'on_policy_policy_correction_qualification' if continuation else 'on_policy_teacher_correction_qualification', 'source_pilot': pilot_dir,
                  'source_trace_sha256': hashlib.sha256(trace_bytes).hexdigest(),
                  'source_initial_proprio_matches': True, 'source_fault': fault,
                  'replayed_prefix_physical_steps': len(prefix), 'teacher_state_access': 'actor_only_current_cameras_proprio_task' if continuation else 'evaluator_only',
                  'teacher_identity': teacher_identity,
                  'orientation_reference': 'policy_controls_orientation' if continuation else orientation_reference, 'no_reset_at_takeover': True, 'no_new_fault_at_takeover': True,
                  'total_physical_cap': 500, 'result': result,
                  'teacher_action_count': len(actions), 'artifact_path': str(out),
                  'training_records_created': False,
                  'limits': 'One training reset; initial actor hash and valid drop agree, not full simulator equivalence or learned recovery.'}
        (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        return report
    finally:
        env.close()
