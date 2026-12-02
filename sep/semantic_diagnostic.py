"""Inference-only language-attention comparison on existing frozen checkpoints."""
import gc
import json
from contextlib import nullcontext
from pathlib import Path
import time

from sep.semantic_attention import causal_language_attention


def balanced_choices(rows, per_label=8):
    selected = []
    for label in ('A', 'B'):
        group = [row for row in rows if row['targets']['answer'] == label]
        if len(group) < per_label:
            raise ValueError('Not enough examples for balanced diagnostic')
        selected.extend(group[:per_label])
    return selected


def run_semantic_diagnostic(checkpoint_path, records_path, training_dir, output_dir):
    import torch
    from PIL import Image
    from sep.shared_training import _load_runtime, _model_forward, _pure_prompt, predict_worker
    from sep.transfer_records import build_transfer_records
    from sep.transfer_training import calibration_prompt

    root = Path(records_path).parent
    dataset = build_transfer_records([json.loads(line) for line in Path(records_path).open() if line.strip()])
    groups = {
        'physical_frame': balanced_choices(dataset['arms']['language_test']),
        'image_arithmetic': balanced_choices(dataset['arms']['irrelevant_language_train']),
        'text_arithmetic': [{'record_id': f'math-{a}-{b}',
            'actor_inputs': {'instruction': f'Is {a} + {b} even (A) or odd (B)? Reply A or B.'},
            'targets': {'answer': 'A' if (a + b) % 2 == 0 else 'B'}}
            for a in range(3, 11) for b in (1, 2)]}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = {'kind': 'frozen_semantic_attention_diagnostic', 'records_path': records_path,
        'checkpoints': [], 'limits': [
            'Inference-only development diagnostic; no training or transfer efficacy claim',
            'Image arithmetic repeats two question templates; text arithmetic has 16 unique questions',
            'Causal eager attention changes computation; this is not a compute-matched benchmark',
            'Production worker attention is restored after every causal context']}
    image_cache = {}

    def images(actor):
        result = []
        for rel in actor.get('images', []):
            path = root / rel
            if path not in image_cache:
                image_cache[path] = Image.open(path).convert('RGB')
            result.append(image_cache[path])
        return result

    for name, adapter in [('base', None), ('inverse_500', str(Path(training_dir) / 'adapter'))]:
        runtime = _load_runtime(checkpoint_path, lora_path=adapter, num_images=2, trainable=False)
        for module in (runtime.model, runtime.action_head, runtime.proprio_projector):
            module.eval()
            module.requires_grad_(False)
        choices = [runtime.tokenizer(letter, add_special_tokens=False).input_ids for letter in ('A', 'B')]
        if any(len(ids) != 1 for ids in choices):
            raise ValueError('Diagnostic requires one-token answer choices')
        choice_ids = [ids[0] for ids in choices]
        first = groups['physical_frame'][0]['actor_inputs']
        primary, wrist = images(first)
        with torch.inference_mode():
            worker_before = predict_worker(runtime, primary, [0.] * 8, first['instruction'], wrist).clone()
        item = {'checkpoint': name, 'adapter_path': adapter,
                'gpu_name': torch.cuda.get_device_name(runtime.device), 'backends': {}}

        for backend in ('bidirectional', 'causal'):
            context = causal_language_attention(runtime.model) if backend == 'causal' else nullcontext({})
            started = time.monotonic()
            with context as info, torch.inference_mode():
                result = {'patch_info': info, 'groups': {}}
                # Small text-only proof avoids retaining long multimodal attention maps.
                tokens = runtime.tokenizer(_pure_prompt('Is three an odd number?'), return_tensors='pt')
                proof = runtime.model(input_ids=tokens.input_ids.to(runtime.device),
                    attention_mask=tokens.attention_mask.to(runtime.device), output_attentions=True,
                    use_cache=False, return_dict=True)
                future_max = max(float(torch.triu(attention.float(), diagonal=1).max().item())
                                 for attention in proof.attentions)
                result['maximum_future_attention'] = future_max
                if backend == 'causal' and (future_max > 1e-6 or info['patched_language_layers'] != 32):
                    raise AssertionError('Causal attention proof failed')
                del proof
                for group, rows in groups.items():
                    predictions = []
                    for row in rows:
                        actor = row['actor_inputs']
                        visual = images(actor)
                        prompt = calibration_prompt(actor, temporal_transition=False) if visual else actor['instruction']
                        kwargs = (torch.zeros((1, 8), dtype=torch.bfloat16, device=runtime.device) if visual else None)
                        model_output, *_ = _model_forward(runtime, visual[0] if visual else None,
                            visual[1] if visual else None, kwargs, _pure_prompt(prompt))
                        probabilities = torch.softmax(model_output.logits[0, -1, choice_ids].float(), dim=-1).cpu().tolist()
                        answer = ('A', 'B')[int(probabilities[1] > probabilities[0])]
                        predictions.append({'record_id': row['record_id'], 'answer': answer,
                            'target': row['targets']['answer'], 'probabilities': probabilities,
                            'correct': answer == row['targets']['answer']})
                    result['groups'][group] = {'examples': len(rows),
                        'unique_questions': len({row['actor_inputs']['instruction'] for row in rows}),
                        'accuracy': sum(row['correct'] for row in predictions) / len(predictions),
                        'rows': predictions}
            result['wall_seconds'] = time.monotonic() - started
            item['backends'][backend] = result
            print(f'{name} {backend}: ' + str({key: value['accuracy'] for key, value in result['groups'].items()}), flush=True)
        with torch.inference_mode():
            worker_after = predict_worker(runtime, primary, [0.] * 8, first['instruction'], wrist)
        if not torch.equal(worker_before, worker_after):
            raise AssertionError('Worker output changed after restoring attention')
        item['worker_prediction_restored_exactly'] = True
        report['checkpoints'].append(item)
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        del runtime, worker_before, worker_after, model_output
        gc.collect()
        torch.cuda.empty_cache()
    return report
