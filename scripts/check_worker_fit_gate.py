"""Apply a frozen train-state fit protocol before further physical evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sep.worker_fit_gate import evaluate_fit_gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'protocol', 'training-report', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    paths = {key: Path(value) for key, value in vars(args).items() if key != 'output'}
    data = {key: json.loads(path.read_text()) for key, path in paths.items()}
    fit, training = data['fit'], data['training_report']
    if fit.get('training_dir') != training.get('artifact_path'):
        raise ValueError('Fit report does not describe the supplied training checkpoint')
    if fit.get('records_path') != training.get('records_path'):
        raise ValueError('Fit audit and training report use different records')
    report = evaluate_fit_gate(fit, data['protocol'])
    report['training_dir'] = fit['training_dir']
    report['inputs'] = {key: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                        for key, path in paths.items()}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key not in {'checks', 'inputs'}}, indent=2))


if __name__ == '__main__':
    main()
