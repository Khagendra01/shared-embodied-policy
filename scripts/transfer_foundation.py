"""Isolated modern VLM environment for transfer-track qualification on Modal."""
import json
from pathlib import Path
import sys

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

app = modal.App('sep-transfer-foundation')
cache = modal.Volume.from_name('sep-model-cache', version=2)
data = modal.Volume.from_name('sep-data')
results = modal.Volume.from_name('sep-results', version=2)
hub_image = modal.Image.debian_slim(python_version='3.11').pip_install('huggingface-hub==0.36.0')
model_image = (hub_image.pip_install('torch==2.8.0', 'torchvision==0.23.0',
    'transformers==4.57.3', 'accelerate==1.11.0', 'Pillow==11.3.0', 'numpy==2.2.6')
    .env({'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_DISABLE_PROGRESS_BARS': '1'})
    .add_local_python_source('sep'))


@app.function(image=hub_image, timeout=1800, retries=0, volumes={'/cache': cache})
def download(provenance):
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(provenance['model_id'], revision=provenance['revision'])
    if info.sha != provenance['revision'] or info.gated:
        raise ValueError('Expected exact public model revision')
    license_name = info.card_data.get('license') if info.card_data else None
    if license_name != provenance['license']:
        raise ValueError('Model license differs from audited metadata')
    destination = Path('/cache') / 'transfer-foundation' / provenance['revision']
    try:
        snapshot_download(provenance['model_id'], revision=provenance['revision'],
            local_dir=str(destination), allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', 'LICENSE'])
        weights = sorted(destination.glob('*.safetensors'))
        if not weights:
            raise ValueError('No safetensor weights were downloaded')
        report = {'kind': 'transfer_foundation_download', 'model': provenance,
            'model_path': str(destination), 'weight_files': [p.name for p in weights],
            'weight_bytes': sum(p.stat().st_size for p in weights), 'license_verified': license_name,
            'gated': bool(info.gated)}
        (destination / 'download-report.json').write_text(json.dumps(report, indent=2) + '\n')
        return report
    finally:
        cache.commit()


@app.function(image=model_image, gpu=['A10', 'L40S'], timeout=1200, retries=0,
              memory=16384, volumes={'/cache': cache, '/data': data, '/results': results})
def evaluate(records_path, provenance, prompt_controls=False, generation_token_limit=128, sanity=False, answer_format=False, answer_style='original_ab', resume_dir=''):
    import importlib.metadata
    import subprocess
    import uuid
    cache.reload()
    data.reload()
    results.reload()
    if resume_dir and (not resume_dir.startswith('/results/') or '..' in Path(resume_dir).parts):
        raise ValueError('Expected cloud partial-result directory')
    if not records_path.startswith('/data/') or '..' in Path(records_path).parts:
        raise ValueError('Expected existing cloud frame records')
    model_path = Path('/cache') / 'transfer-foundation' / provenance['revision']
    saved = json.loads((model_path / 'download-report.json').read_text())
    if saved['model']['revision'] != provenance['revision']:
        raise ValueError('Cached model provenance mismatch')
    from sep.qwen_foundation import evaluate_foundation, validate_model_provenance
    from sep.source_snapshot import snapshot_sources
    provenance = validate_model_provenance(provenance)
    destination = Path('/results') / (('qwen-answer-format-' if answer_format else 'qwen-sanity-' if sanity else 'qwen-foundation-') + uuid.uuid4().hex[:12])
    snapshot_sources(destination / 'source', __file__)
    print(f'Cloud foundation qualification directory: {destination}', flush=True)
    try:
        if answer_format:
            from sep.qwen_sanity import evaluate_answer_format
            report = evaluate_answer_format(str(model_path), str(destination),
                model_id=provenance['model_id'], model_revision=provenance['revision'])
        elif sanity:
            from sep.qwen_sanity import evaluate_sanity
            report = evaluate_sanity(str(model_path), records_path, str(destination),
                model_id=provenance['model_id'], model_revision=provenance['revision'])
        else:
            report = evaluate_foundation(
                str(model_path), records_path, str(destination),
                prompt_controls=prompt_controls,
                generation_token_limit=generation_token_limit,
                answer_style=answer_style,
                progress_commit=results.commit, resume_dir=resume_dir or None,
                model_id=provenance['model_id'], model_revision=provenance['revision'])
        report['artifact_path'] = str(destination)
        report['provenance'] = provenance
        report['installed_dependencies'] = {name: importlib.metadata.version(name) for name in provenance['dependencies']}
        (destination / 'requirements.freeze.txt').write_text(
            subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
        (destination / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        return report
    finally:
        results.commit()


@app.local_entrypoint()
def main(job: str = 'download', records: str = '', output: str = '',
         model_lock: str = 'configs/transfer_foundation.lock.json',
         generation_token_limit: int = 128,
         answer_style: str = 'original_ab', resume_dir: str = '', submit_only: bool = False):
    from sep.qwen_foundation import validate_model_provenance
    if not output:
        raise ValueError('Pass an explicit --output artifact path')
    provenance = validate_model_provenance(json.loads(Path(model_lock).read_text(encoding='utf-8')))
    if submit_only:
        if job not in {'evaluate', 'prompt-controls'}:
            raise ValueError('submit-only supports evaluate and prompt-controls')
        call = evaluate.spawn(records, provenance, job == 'prompt-controls', generation_token_limit,
                              False, False, answer_style, resume_dir)
        receipt = {'kind': 'modal_job_submission', 'job': job, 'call_id': call.object_id,
                   'app_id': app.app_id, 'requested_output': output, 'status': 'submitted'}
        path = Path(output).with_suffix('.submission.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(receipt, indent=2))
        return
    report = download.remote(provenance) if job == 'download' else evaluate.remote(
        records, provenance, job == 'prompt-controls', generation_token_limit, job == 'sanity', job == 'answer-format', answer_style, resume_dir) if job in {
            'evaluate', 'prompt-controls', 'sanity', 'answer-format'} else None
    if report is None:
        raise ValueError('job must be download, evaluate, prompt-controls, sanity, or answer-format')
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    display = {k: v for k, v in report.items() if k not in {'rows', 'predictions', 'groups', 'orders'}}
    if 'groups' in report:
        display['groups'] = {name: {k: v for k, v in group.items() if k != 'rows'}
                             for name, group in report['groups'].items()}
    if 'orders' in report:
        display['orders'] = {name: {group: {k: v for k, v in value.items() if k != 'rows'}
            for group, value in order.items() if group in {'canonical', 'legacy_forced_then_generate', 'canonical_after_image_prime', 'free_response_addition'}}
            for name, order in report['orders'].items()}
    print(json.dumps(display, indent=2))
