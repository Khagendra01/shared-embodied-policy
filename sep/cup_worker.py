"""Bounded physical competence checks for the custom learned worker."""
from __future__ import annotations

import json
import time
from pathlib import Path


def evaluate_cup_worker(checkpoint_path: str, output_dir: str, *, training_dir: str = '',
                        family: str = 'dev', seeds: tuple[int, ...] = (0,), max_steps: int = 500,
                        records_path: str = '', camera_model: str = 'pan_both_v1', runtime=None,
                        history_steps: int = 0) -> dict:
    import numpy as np
    import torch
    import imageio.v2 as video
    from PIL import Image
    from experiments.robot.openvla_utils import resize_image_for_policy
    from experiments.robot.libero.libero_utils import quat2axisangle
    from sep.shared_training import load_shared, predict_worker
    from sep.demonstrations import denormalize_controller_action
    from sep.cup_env import CupToTrayEnv
    from sep.terminal_verification import verify_terminal_placement
    if history_steps not in (0, 8):
        raise ValueError('history_steps must be 0 or 8')

    if not 30 < max_steps <= 500 or not 1 <= len(seeds) <= 8:
        raise ValueError('Bound evaluation to 1..8 episodes and 31..500 physical steps')
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if runtime is None:
        runtime = load_shared(checkpoint_path,
                              lora_path=str(Path(training_dir) / 'shared_adapter') if training_dir else None,
                              num_images=4 if history_steps else 2)
    if runtime.num_images != (4 if history_steps else 2):
        raise ValueError('Runtime image count does not match actor history configuration')
    stats = runtime.model.norm_stats[runtime.normalization_key]['action']
    supervisor_report = None
    if records_path:
        from sep.supervisor_evaluation import evaluate_supervisor
        supervisor_report = evaluate_supervisor(runtime, records_path, family)
    results = []
    for seed in seeds:
        env = CupToTrayEnv(family, seed, 'clean', resolution=256, camera_model=camera_model)
        episode = root / f'{family}-seed{seed}'
        episode.mkdir()
        latencies = []
        predicate = released = False
        frames = []
        policy_steps = 0
        terminal_steps = 0
        stable_success = False
        reason = 'physical_step_limit'
        try:
            obs = env.reset()
            from sep.history_runtime import RobotActorHistory
            history = RobotActorHistory() if history_steps else None
            if history:
                history.observe(env.steps, obs)
            env._rollout_max_steps = max_steps
            for _ in range(30):
                if history:
                    history.action(env.steps, [0., 0., 0., 0., 0., 0., -1.])
                obs, *_ = env.step([0., 0., 0., 0., 0., 0., -1.])
                if history:
                    history.observe(env.steps, obs)
            queue = []
            with (episode / 'actions.jsonl').open('w') as log, torch.inference_mode():
                while env.steps < max_steps:
                    frame = np.asarray(obs['agentview_image'])[::-1, ::-1]
                    frames.append(frame.copy())
                    if not queue:
                        image = Image.fromarray(np.asarray(resize_image_for_policy(frame, 224))).convert('RGB')
                        wrist = Image.fromarray(np.asarray(resize_image_for_policy(
                            np.asarray(obs['robot0_eye_in_hand_image'])[::-1, ::-1], 224))).convert('RGB')
                        proprio = np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']),
                                                  obs['robot0_gripper_qpos']]).tolist()
                        torch.cuda.synchronize()
                        started = time.monotonic()
                        chunk = predict_worker(runtime, image, proprio, env.spec['task_language'], wrist,
                            actor_history=history.inputs(env.steps) if history else None).numpy()
                        torch.cuda.synchronize()
                        latencies.append(time.monotonic() - started)
                        if chunk.shape != (8, 7) or not np.isfinite(chunk).all():
                            raise ValueError('Invalid learned worker output')
                        queue = list(chunk)
                    normalized = queue.pop(0).tolist()
                    action = denormalize_controller_action(np.clip(normalized, -1., 1.), stats)
                    action = np.clip(action, -1., 1.).tolist()
                    action[-1] = 1. if action[-1] > 0 else -1.
                    log.write(json.dumps({'step': env.steps, 'normalized_prediction': normalized,
                                          'executed_action': action}) + '\n')
                    if history:
                        history.action(env.steps, action)
                    obs, _, _, _ = env.step(action)
                    if history:
                        history.observe(env.steps, obs)
                    policy_steps += 1
                    # Evaluation-only success, stricter than an object hovering
                    # inside the tray bounds while still being grasped.
                    predicate = bool(env._base_env()._check_success())
                    qpos = np.asarray(obs['robot0_gripper_qpos'])
                    released = bool(qpos[0] > .03 and qpos[1] < -.03)
                    if predicate and released:
                        verification = verify_terminal_placement(env, obs, frames, max_steps)
                        obs = verification['obs']
                        terminal_steps = verification['steps']
                        stable_success = verification['success']
                        reason = verification['reason']
                        for row in verification['trace']:
                            log.write(json.dumps(row) + '\n')
                        predicate = bool(env._base_env()._check_success())
                        qpos = obs['robot0_gripper_qpos']
                        released = bool(qpos[0] > .03 and qpos[1] < -.03)
                        break
            if frames:
                with video.get_writer(str(episode / 'rollout.mp4'), fps=20) as writer:
                    for frame in frames:
                        writer.append_data(frame)
            result = {'family': family, 'seed': seed, 'condition': 'clean',
                      'camera_model': camera_model,
                      'success': stable_success, 'reason': reason, 'bddl_success': predicate,
                      'gripper_open': released, 'physical_steps': env.steps,
                      'warmup_physical_steps': 30, 'policy_physical_steps': policy_steps,
                      'terminal_settle_physical_steps': terminal_steps,
                      'terminal_criterion': '20 settling steps; final5 satisfy BDDL, open gripper, no gripper/mug contact',
                      'step_cap_includes_warmup': True,
                      'warmup_action': [0., 0., 0., 0., 0., 0., -1.],
                      'queries': len(latencies), 'query_seconds': latencies,
                      'normalization_key': runtime.normalization_key}
            (episode / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
            results.append(result)
            print(f'worker {family} seed {seed}: success={result["success"]} steps={env.steps}', flush=True)
        finally:
            env.close()
    report = {'kind': 'custom_cup_worker_competence_development_check',
              'camera_model': camera_model,
              'gpu_name': torch.cuda.get_device_name(runtime.device),
              'training_dir': training_dir or None, 'num_images': runtime.num_images,
              'actor_history_steps': history_steps,
              'episodes': results, 'success_count': sum(row['success'] for row in results),
              'supervisor_offline': supervisor_report,
              'artifact_path': str(root),
              'limits': 'Clean worker-only competence check; no supervisor efficacy, final held-out claim, or five-arm comparison'}
    (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
