"""Validate the three same-runtime goal-message variants and save their outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sep.goal_pilot_comparison import VARIANTS, compare_goal_pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', required=True)
    for name in ('original', 'revised', 'baseline'):
        parser.add_argument('--' + name, required=True)
        parser.add_argument('--' + name + '-audit', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    inputs = {key: Path(value) for key, value in vars(args).items() if key != 'output'}
    data = {key: json.loads(path.read_text()) for key, path in inputs.items()}
    names = ('original', 'revised', 'baseline')
    report = compare_goal_pilot(data['summary'],
        {variant: data[name] for variant, name in zip(VARIANTS, names)},
        {variant: data[name + '_audit'] for variant, name in zip(VARIANTS, names)})
    report['inputs'] = {key: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                        for key, path in inputs.items()}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'inputs'}, indent=2))


if __name__ == '__main__':
    main()
