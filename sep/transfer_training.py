"""Bounded shared-core inverse-dynamics pilot; no robot-transfer claim."""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

CAMERA_FIELDS = ("camera_position_world_m", "camera_rotation_world_from_camera",
                 "camera_intrinsics", "camera_id")


def _safe_camera(value: dict) -> dict:
    return {key: value[key] for key in CAMERA_FIELDS if key in value}


def _safe_pixel_frame(value: dict) -> dict:
    raw = value.get("raw_frame", {})
    model = value.get("model_input_frame", {})
    transform = value.get("transform", {})
    raw_to_model = transform.get("raw_to_model", {})
    return {
        "raw_frame": {key: raw[key] for key in ("width_px", "height_px", "coordinate_origin",
                                                   "pixel_coordinates") if key in raw},
        "model_input_frame": {key: model[key] for key in ("width_px", "height_px",
                                                              "coordinate_origin") if key in model},
        "transform": {
            "kind": transform.get("kind"),
            "crop_area_fraction": transform.get("crop_area_fraction"),
            "crop_side_fraction": transform.get("crop_side_fraction"),
            "raw_to_model": {axis: {key: raw_to_model[axis][key] for key in ("scale", "offset")
                                     if key in raw_to_model.get(axis, {})}
                             for axis in ("u_model_px", "v_model_px") if axis in raw_to_model},
        },
    }


def _prompt_camera_context(actor: dict) -> str:
    parts = []
    cameras = actor.get("image_camera_calibrations")
    if cameras is not None:
        parts.append("Declared per-image camera calibrations (same order as images): " +
                     json.dumps([_safe_camera(item) for item in cameras], separators=(",", ":")))
    pixel_frame = actor.get("pixel_coordinate_frame")
    if pixel_frame is not None:
        parts.append("Calibration pixel coordinate frames and raw-to-model mapping: " +
                     json.dumps(_safe_pixel_frame(pixel_frame), separators=(",", ":")))
    heights = actor.get("toy_marker_center_heights_m")
    if heights is not None:
        parts.append("Global toy marker-center height constants: " + json.dumps({
            key: heights[key] for key in ("eef_marker_center", "target_marker_center", "scope")
            if key in heights}, separators=(",", ":")))
    return "\n".join(parts)


def calibration_prompt(actor: dict, *, temporal_transition: bool = True) -> str:
    """Serialize declared observable calibration, never evaluator labels."""
    probes = []
    for probe in actor.get('calibration_observations', []):
        selected = {key: probe[key] for key in (
            'command_numeric_device_axes_m', 'eef_before_position_robot_base_xy_m',
            'eef_after_position_robot_base_xy_m', 'eef_before_pixel_xy',
            'eef_after_pixel_xy') if key in probe}
        for camera_key in ('before_camera_calibration', 'after_camera_calibration'):
            if camera_key in probe:
                selected[camera_key] = _safe_camera(probe[camera_key])
        probes.append(selected)
    image_context = ('The two images show observations in temporal order. '
                     if temporal_transition else
                     'The two images show the current marker and target scene. '
                     'Use the declared probes only as calibration context. ')
    camera_context = _prompt_camera_context(actor)
    return (image_context +
            'Known calibration probes (robot-base positions and device commands, meters): '
            + json.dumps(probes, separators=(',', ':')) +
            ('\n' + camera_context if camera_context else '') + '\n' + actor['instruction'])


def _choice_summary(rows: list[dict]) -> dict:
    return {'accuracy': sum(row['correct'] for row in rows) / len(rows) if rows else None,
            'examples': len(rows), 'rows': rows}


def train_transfer(checkpoint_path: str, records_path: str, output_dir: str,
                   *, arm: str, steps: int = 20, seed: int = 7) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from sep.shared_training import _load_runtime, _model_forward, _pure_prompt
    from sep.transfer_records import build_transfer_records

    allowed = {'intact_inverse_dynamics', 'matched_passive_pixel_dynamics',
               'shuffled_inverse_dynamics', 'goal_readout_discovery'}
    if arm not in allowed or not 1 <= steps <= 500:
        raise ValueError('Expected a controlled motor arm and 1..500 steps')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    source = Path(records_path)
    rows = [json.loads(line) for line in source.open() if line.strip()]
    data = build_transfer_records(rows)
    if not data["action_to_language_ready"]:
        raise ValueError("Independent prediction transitions required; calibration completion admits a shortcut")
    root = source.parent
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runtime = _load_runtime(checkpoint_path, num_images=2, trainable=True)
    # This pilot has no robot state. A fixed zero vector carries no label.
    proprio = torch.zeros((1, 8), dtype=torch.bfloat16, device=runtime.device)
    runtime.proprio_projector.requires_grad_(False)
    runtime.action_head.requires_grad_(False)
    goal_readout_mode = arm == 'goal_readout_discovery'
    head = torch.nn.Linear(runtime.model.llm_dim, 2).to(runtime.device)
    parameters = [p for p in runtime.model.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    training = data['arms'][arm]
    target_key = 'observed_pixel_delta' if arm == 'matched_passive_pixel_dynamics' else 'command_m'
    motor_test = data['arms']['goal_readout_test' if goal_readout_mode
                            else 'inverse_dynamics_test']
    # Scale each regression task to unit RMS using discovery targets only.
    scale = float(np.sqrt(np.mean(np.square([r['targets'][target_key] for r in training]))))
    if scale <= 0:
        raise ValueError('Degenerate training targets')
    image_cache = {}
    def images_for_inputs(actor_inputs):
        result = []
        for rel in actor_inputs['images']:
            path = root / rel
            if path not in image_cache:
                image_cache[path] = Image.open(path).convert('RGB')
            result.append(image_cache[path])
        return result
    def images(row):
        return images_for_inputs(row['actor_inputs'])
    def forward(row):
        primary, secondary = images(row)
        actor = dict(row['actor_inputs'])
        if not goal_readout_mode:
            # Identical instructions/context in inverse-dynamics motor arms.
            # The command being predicted stays absent from actor inputs.
            actor['instruction'] = 'Infer the two numerical coordinates of this observed marker transition.'
        prompt = calibration_prompt(actor, temporal_transition=not goal_readout_mode)
        return _model_forward(runtime, primary, secondary, proprio,
                              _pure_prompt(prompt))[0]
    choices = [runtime.tokenizer(letter, add_special_tokens=False).input_ids for letter in ['A', 'B']]
    if any(len(ids) != 1 for ids in choices):
        raise ValueError('QA choices must be single tokens')
    choice_ids = [ids[0] for ids in choices]
    def evaluate():
        runtime.model.eval()
        head.eval()
        answers = []
        format_answers = []
        regression = {}
        def predict_choice(actor_inputs):
            primary, secondary = images_for_inputs(actor_inputs)
            output = _model_forward(runtime, primary, secondary, proprio,
                                    _pure_prompt(calibration_prompt(
                                        actor_inputs, temporal_transition=False)))[0]
            logits = output.logits[0, -1, choice_ids].float()
            return ['A', 'B'][int(logits.argmax())]

        with torch.inference_mode():
            for name, examples in [("discovery", training),
                                   ("test", motor_test)]:
                squared_errors = []
                for row in examples:
                    output = forward(row)
                    prediction = head(output.hidden_states[-1][:, -1].float()) * scale
                    target = torch.tensor([row['targets'][target_key]], dtype=torch.float32,
                                          device=runtime.device)
                    squared_errors.extend((prediction - target).square().flatten().cpu().tolist())
                regression[name] = {'rmse': float(np.sqrt(np.mean(squared_errors))),
                                    'units': 'pixel' if target_key == 'observed_pixel_delta' else 'meter',
                                    'examples': len(examples)}
            for row in data['arms']['language_test']:
                answer = predict_choice(row['actor_inputs'])
                # Access answer labels only after the actor-only model forward.
                target = row['targets']['answer']
                answers.append({'record_id': row['record_id'], 'scene_family': row['scene_family'],
                                'device_id': row['device_id'], 'answer': answer,
                                'target': target, 'correct': answer == target})
            for row in data['arms']['irrelevant_language_train']:
                answer = predict_choice(row['actor_inputs'])
                # This is an answer-format probe, not a physical relation label.
                target = row['targets']['answer']
                format_answers.append({'record_id': row['record_id'],
                                       'scene_family': row['scene_family'],
                                       'device_id': row['device_id'], 'answer': answer,
                                       'target': target, 'correct': answer == target})
        runtime.model.train()
        head.train()
        return {**_choice_summary(answers), 'regression': regression,
                'format_control': {'kind': 'unrelated_arithmetic_AB_format_diagnostic',
                                   **_choice_summary(format_answers)}}
    before = evaluate()
    order = list(range(len(training)))
    rng = random.Random(seed)
    losses = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(steps):
        if step % len(order) == 0:
            rng.shuffle(order)
        row = training[order[step % len(order)]]
        optimizer.zero_grad(set_to_none=True)
        output = forward(row)
        prediction = head(output.hidden_states[-1][:, -1].float())
        target = torch.tensor([row['targets'][target_key]], dtype=torch.float32, device=runtime.device) / scale
        loss = torch.nn.functional.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite transfer loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 10 == 0:
            print(f'{arm} step {step+1}/{steps}: loss={losses[-1]:.5f}', flush=True)
    torch.cuda.synchronize()
    training_seconds = time.monotonic() - start
    after = evaluate()
    runtime.model.save_pretrained(out / 'adapter')
    torch.save({'state_dict': head.state_dict(), 'target_scale': scale, 'target_key': target_key}, out / 'numeric_head.pt')
    report = {'kind': ('shared_core_common_goal_readout_pretraining_pilot'
                       if goal_readout_mode else 'shared_core_inverse_dynamics_transfer_pilot'),
              'arm': arm, 'seed': seed,
              'steps': steps, 'training_examples': len(training), 'test_examples': len(motor_test),
              'qa_test_examples': len(before['rows']),
              'records_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'training_seconds': training_seconds, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
              'losses': losses, 'qa_before': before, 'qa_after': after,
              'accuracy_delta': after['accuracy'] - before['accuracy'],
              'target_scale_train_only': scale,
              'limits': (['Common goal-displacement motor-readout pretraining only; this is not language-to-action transfer',
                          'QA before/after values are diagnostics, not evidence of language-to-action efficacy',
                          'Unrelated arithmetic A/B accuracy is an answer-format diagnostic and cannot establish physical relation',
                          'Before/after QA and format-control scores are development diagnostics, not final evaluation',
                          'Single-seed bounded pilot; no significance or transfer conclusion',
                          'Measured elapsed training time, not a FLOP-matched final comparison']
                         if goal_readout_mode else
                         ['Single-seed bounded pilot; no significance or transfer conclusion',
                          'State-and-image calibration is available identically in all arms',
                          'Unrelated arithmetic A/B accuracy is an answer-format diagnostic and cannot establish physical relation',
                          'Before/after QA and format-control scores are development diagnostics, not final evaluation',
                          'Inverse dynamics, not robot imitation; no physical action success evaluated',
                          'Measured elapsed training time, not a FLOP-matched final comparison']),
              'language_to_action_transfer_evaluated': False,
              'artifact_path': str(out)}
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
