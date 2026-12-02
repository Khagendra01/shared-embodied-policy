"""Read-only, standard-library audit of cup demonstration contracts."""
import hashlib
import json
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from sep.demonstrations import denormalize_controller_action, vector
from sep.shared_training import load_manifest
from sep.actor_history import HISTORY_STEPS, validate_actor_history


def _validate_png_header(image_path: str) -> None:
    image = Path(image_path)
    with image.open('rb') as stream:
        header = stream.read(24)
    if header[:8] != b'\x89PNG\r\n\x1a\n' or struct.unpack('>II', header[16:24]) != (224, 224):
        raise ValueError(f'Expected actual 224x224 PNG actor image: {image}')


def _resolved(path_value: str, base: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else base / path


def audit_actor_history_metadata(rows: list[dict], manifest: dict,
                                 base_dir: str | Path) -> dict:
    """Check declared history paths and timestep causality, without reading simulator state."""
    history_steps = manifest.get('history_steps', 0)
    if type(history_steps) is not int or history_steps not in (0, HISTORY_STEPS):
        raise ValueError('manifest history_steps must be 0 or 8')
    visual_rows = [row for row in rows if row.get('role') in {'worker', 'supervisor'}]
    present = [row for row in visual_rows if 'actor_history' in row]
    if history_steps == HISTORY_STEPS and len(present) != len(visual_rows):
        raise ValueError('history-enabled manifest has visual rows missing actor_history')
    if history_steps != HISTORY_STEPS and present:
        raise ValueError('actor_history rows require manifest history_steps=8')
    if history_steps == HISTORY_STEPS and manifest.get('num_images') != 4:
        raise ValueError('history-enabled manifest must declare num_images=4')

    base = Path(base_dir)
    # Cross-check histories against a saved current observation when that
    # episode/timestep is represented by another actor row.
    current: dict[tuple[str, int], tuple[Path, Path]] = {}
    for row in visual_rows:
        if 'image_path' not in row or 'wrist_image_path' not in row:
            continue
        key = (row['episode_id'], row['timestep'])
        pair = (_resolved(row['image_path'], base), _resolved(row['wrist_image_path'], base))
        previous = current.setdefault(key, pair)
        if previous != pair:
            raise ValueError('actor rows disagree on current images for one episode/timestep')

    history_paths: set[str] = set()
    history_actions = 0
    custom_cup_causal_audit = (history_steps == HISTORY_STEPS and
                                manifest.get('kind') == 'custom_cup_expert_collection')
    replay_rows = [row for row in present
                   if row.get('source') == 'on_policy_worker_only_physical_replay']
    replay_ordinals: dict[tuple[str, int], set[int]] = {}
    for row in present:
        history = validate_actor_history(row['actor_history'])
        history_actions += len(history['recent_controller_actions'])
        ext = _resolved(history['image_path'], base)
        wrist = _resolved(history['wrist_image_path'], base)
        history_paths.update((str(ext), str(wrist)))
        if not custom_cup_causal_audit:
            continue
        replay = row.get('source') == 'on_policy_worker_only_physical_replay'
        if replay:
            timestep = row.get('timestep')
            physical_step = row.get('physical_step')
            if (type(timestep) is not int or timestep < 0 or
                    type(physical_step) is not int or physical_step < 0):
                raise ValueError('replay history rows require non-negative integer timestep and physical_step')
            capture_ordinal = timestep - physical_step * 1000
            if not 0 <= capture_ordinal < 1000:
                raise ValueError('replay timestep does not match physical_step and capture ordinal encoding')
            ordinal_set = replay_ordinals.setdefault((row['episode_id'], physical_step), set())
            if capture_ordinal in ordinal_set:
                raise ValueError('replay capture ordinal is duplicated for one physical step')
            ordinal_set.add(capture_ordinal)
            offset = history['physical_steps_ago']
            expected_offset = min(physical_step, HISTORY_STEPS)
            if offset != expected_offset:
                raise ValueError('replay actor history offset is not causal for the current physical step')
            if len(history['recent_controller_actions']) != offset:
                raise ValueError('replay history action window length does not match physical_steps_ago')
            current_ext = _resolved(row['image_path'], base)
            current_wrist = _resolved(row['wrist_image_path'], base)
            expected_prefix = f'{timestep:08d}'
            expected_names = (f'{expected_prefix}-history-0.png', f'{expected_prefix}-history-1.png')
            if (ext.parent != current_ext.parent or wrist.parent != current_ext.parent or
                    current_wrist.parent != current_ext.parent):
                raise ValueError('replay history and current PNGs must share the episode directory')
            if (current_ext.name != f'{expected_prefix}-image.png' or
                    current_wrist.name != f'{expected_prefix}-wrist.png' or
                    ext.name != expected_names[0] or wrist.name != expected_names[1]):
                raise ValueError('replay history/current PNG filenames do not match encoded timestep')
            continue
        timestep = row.get('timestep')
        offset = history['physical_steps_ago']
        if type(timestep) is not int or timestep < 0:
            raise ValueError('history rows require a non-negative integer timestep')
        expected_offset = min(timestep, HISTORY_STEPS)
        past_index = timestep - offset
        if offset != expected_offset or past_index < 0:
            raise ValueError('actor history offset is not causal for the current timestep')
        current_ext = _resolved(row['image_path'], base)
        current_wrist = _resolved(row['wrist_image_path'], base)
        if (ext.parent != current_ext.parent or wrist.parent != current_ext.parent or
                current_wrist.parent != current_ext.parent):
            raise ValueError('history and current camera PNGs must share the episode directory')
        if ext.name != f'{past_index:04d}-image_path.png' or wrist.name != f'{past_index:04d}-wrist_image_path.png':
            raise ValueError('history PNG filenames do not match the declared past timestep')
        if len(history['recent_controller_actions']) != offset:
            raise ValueError('history action window length does not match physical_steps_ago')
        prior_pair = current.get((row['episode_id'], past_index))
        if prior_pair is not None and (ext, wrist) != prior_pair:
            raise ValueError('history PNGs disagree with the saved current images at the declared past timestep')
    for key, ordinals in replay_ordinals.items():
        if ordinals != set(range(len(ordinals))):
            raise ValueError(f'replay capture ordinals are not contiguous for episode/step {key}')
    return {'history_rows': len(present), 'history_actions': history_actions,
            'history_images': len(history_paths), 'history_image_paths': history_paths,
            'causality_audited': custom_cup_causal_audit and
                                  (not manifest.get('on_policy_supervisor_replay') or bool(replay_rows))}


def audit_collection(records_path: str) -> dict:
    path = Path(records_path)
    manifest = json.loads((path.parent / 'manifest.json').read_text())
    if manifest.get('train_eligible') is not True:
        raise ValueError('Collection failed the physical oracle gate')
    if not manifest.get('warmup_excluded_from_imitation'):
        raise ValueError('Collection still teaches reset-settling actions to the learned worker')
    replay = manifest.get('on_policy_supervisor_replay')
    if replay and not replay.get('ready_for_training'):
        raise ValueError('On-policy replay agreement checks failed')
    layout_splits = {}
    for episode in manifest['episodes']:
        layout = {field: episode['task_spec'][field]
                  for field in ['cup_xy_m', 'tray_xy_m', 'camera_yaw_deg', 'objects']}
        camera_model = episode['task_spec'].get('camera_model', 'pan_both_v1')
        if camera_model != 'pan_both_v1':
            layout['camera_model'] = camera_model
        digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
        previous = layout_splits.setdefault(digest, episode['split'])
        if previous != episode['split']:
            raise ValueError('Actual scene geometry crosses collection splits')
    rows = load_manifest(path, validation_workers=8)
    history_audit = audit_actor_history_metadata(rows, manifest, path.parent)
    statistics = json.loads((path.parent / 'normalization.json').read_text())
    classes = {split: Counter() for split in ['train', 'dev', 'test']}
    roles = {split: Counter() for split in classes}
    images = set()
    actions_checked = 0
    max_error = 0.
    for row in rows:
        roles[row['split']][row['role']] += 1
        for field in ['image_path', 'wrist_image_path']:
            if field in row:
                image = Path(row[field])
                images.add(str(image))
        if row['role'] == 'supervisor':
            classes[row['split']][row['decision']] += 1
        if row['role'] == 'worker':
            if row['timestep'] < manifest['initial_settle_physical_steps']:
                raise ValueError('Worker target occurs during executor-managed reset settling')
            original = row.get('controller_actions')
            if not isinstance(original, list) or len(original) != 8:
                raise ValueError('Raw expert commands are required for round-trip auditing')
            for normalized, raw in zip(row['normalized_actions'], original):
                raw = vector(raw, 7)
                restored = denormalize_controller_action(normalized, statistics[row['normalization_key']]['action'])
                error = max(abs(float(a) - float(b)) for a, b in zip(restored, raw))
                if error > 1e-6:
                    raise ValueError('Normalization clipped or changed an expert controller command')
                max_error = max(max_error, error)
                actions_checked += 1
    images.update(history_audit['history_image_paths'])
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(_validate_png_header, sorted(images)))
    for split, counts in classes.items():
        if set(counts) != {'WAIT', 'ACCEPT', 'REVISE', 'VERIFY'}:
            raise ValueError(f'{split} is missing a supervisor decision class')
    report = {'kind': 'cup_collection_contract_audit',
            'records_path': str(path), 'records_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'record_count': len(rows), 'role_counts': {s: dict(c) for s, c in roles.items()},
            'supervisor_decisions': {s: dict(c) for s, c in classes.items()},
            'unique_png_headers_checked': len(images), 'controller_actions_roundtripped': actions_checked,
            'maximum_roundtrip_error': max_error, 'physical_oracle_gate': True,
            'distinct_layouts_independently_audited': len(layout_splits),
            'limits': 'Checks saved contracts and PNG headers; not an independent physics or model-efficacy evaluation'}
    if manifest.get('history_steps') == HISTORY_STEPS:
        report.update(history_rows=history_audit['history_rows'],
                      history_actions=history_audit['history_actions'],
                      history_images=history_audit['history_images'],
                      history_causality_audited=history_audit['causality_audited'],
                      history_evidence_limit='Checks declared actor-visible timestep/path causality; not full simulator equivalence.')
    return report


def compare_start_examples(previous_records_path: str, active_records_path: str) -> dict:
    """Compare old settling targets with the first actual-control observation."""
    previous = [json.loads(line) for line in Path(previous_records_path).open()]
    active = [json.loads(line) for line in Path(active_records_path).open()]
    comparisons = []
    for split in ['train', 'dev', 'test']:
        old = next(row for row in previous if row['role'] == 'worker' and row['split'] == split
                   and row['episode_id'].endswith('-clean') and row['timestep'] == 16)
        new = min((row for row in active if row['role'] == 'worker' and row['split'] == split
                   and row['episode_id'].endswith('-clean')), key=lambda row: row['timestep'])
        images_equal = {field: hashlib.sha256(Path(old[field]).read_bytes()).digest() ==
                        hashlib.sha256(Path(new[field]).read_bytes()).digest()
                        for field in ['image_path', 'wrist_image_path']}
        comparisons.append({'split': split, 'old_timestep': old['timestep'], 'new_timestep': new['timestep'],
                            'identical_saved_images': images_equal,
                            'maximum_proprio_difference': max(abs(a-b) for a, b in zip(old['proprio'], new['proprio'])),
                            'old_first_controller_action': old['controller_actions'][0],
                            'new_first_controller_action': new['controller_actions'][0]})
    return {'kind': 'reset_settling_target_alias_audit', 'comparisons': comparisons,
            'interpretation': 'Reports actual saved observation similarity and incompatible wait/move targets; no claim that this alone explains every learned failure.'}
