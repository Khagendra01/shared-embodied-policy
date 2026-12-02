"""Class-aware held-out checkpoint evaluation, separate from physics efficacy."""
from collections import Counter
from sep.shared_training import DECISIONS, load_manifest, score_supervisor


def evaluate_supervisor(runtime, records_path: str, split: str) -> dict:
    import torch
    from PIL import Image
    manifest = load_manifest(records_path, validation_workers=8)
    visual = [row for row in manifest if row['role'] != 'language_retention']
    history_flags = [row.get('actor_history') is not None for row in visual]
    if any(history_flags) and not all(history_flags):
        raise ValueError('visual records must either all include actor_history or none')
    num_images = (4 if history_flags and all(history_flags) else
                  2 if any(row.get('wrist_image_path') for row in visual) else 1)
    if runtime.num_images != num_images:
        raise ValueError(f'evaluation runtime num_images={runtime.num_images} does not match records ({num_images})')
    rows = [row for row in manifest
            if row['role'] == 'supervisor' and row['split'] == split]
    if not rows or set(row['decision'] for row in rows) != set(DECISIONS):
        raise ValueError('Checkpoint evaluation requires every decision class')
    counts = Counter()
    correct = Counter()
    confusion = {label: Counter() for label in DECISIONS}
    outputs = []
    with torch.inference_mode():
        for row in rows:
            image = Image.open(row['image_path']).convert('RGB')
            wrist = Image.open(row['wrist_image_path']).convert('RGB') if row.get('wrist_image_path') else None
            history = None
            if row.get('actor_history') is not None:
                history = dict(row['actor_history'])
                history['_images'] = (
                    Image.open(history['image_path']).convert('RGB'),
                    Image.open(history['wrist_image_path']).convert('RGB'))
            scores = score_supervisor(runtime, image, row['proprio'], row['instruction'],
                                      row['event_type'], wrist, actor_history=history)
            predicted = max(scores, key=scores.get)
            actual = row['decision']
            counts[actual] += 1
            correct[actual] += predicted == actual
            confusion[actual][predicted] += 1
            outputs.append({'episode_id': row['episode_id'], 'timestep': row['timestep'],
                            'source': row.get('source', 'expert_collection'),
                            'actual': actual, 'predicted': predicted, 'scores': scores})
    recall = {label: correct[label] / counts[label] for label in DECISIONS}
    blocking = [row for row in outputs if row['actual'] != 'WAIT']
    source_metrics = {}
    for source in sorted({row['source'] for row in outputs}):
        group = [row for row in outputs if row['source'] == source]
        present = sorted({row['actual'] for row in group})
        recalls = [sum(row['actual'] == label and row['predicted'] == label for row in group) /
                   sum(row['actual'] == label for row in group) for label in present]
        source_metrics[source] = {'examples': len(group), 'present_classes': present,
            'accuracy': sum(row['actual'] == row['predicted'] for row in group) / len(group),
            'balanced_accuracy_present_classes': sum(recalls) / len(recalls)}
    return {'split': split, 'examples': len(rows), 'num_images': num_images,
            'actor_history_version': 'actor_window8_v1' if num_images == 4 else None,
            'class_counts': dict(counts),
            'accuracy': sum(correct.values()) / len(rows),
            'balanced_accuracy': sum(recall.values()) / len(recall),
            'blocking_accuracy': sum(row['actual'] == row['predicted'] for row in blocking) / len(blocking),
            'recall': recall, 'confusion': {label: dict(counts) for label, counts in confusion.items()},
            'source_metrics': source_metrics,
            'rows': outputs, 'limits': 'Offline labeled-state evaluation; replay training examples are not held out; no closed-loop supervisor benefit established'}
