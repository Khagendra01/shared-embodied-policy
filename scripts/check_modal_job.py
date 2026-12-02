"""Poll one submitted Modal call without cancelling it or keeping a client open."""
import argparse
import json
from pathlib import Path


def main():
    import modal
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('submission')
    args = parser.parse_args()
    receipt_path = Path(args.submission)
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('kind') != 'modal_job_submission':
        raise ValueError('Expected a saved Modal job submission receipt')
    call = modal.FunctionCall.from_id(receipt['call_id'])
    try:
        result = call.get(timeout=0)
    except TimeoutError:
        print(json.dumps({'status': 'pending', 'call_id': receipt['call_id']}))
        return
    output = Path(receipt['requested_output'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    receipt['status'] = 'completed'
    receipt['artifact_path'] = result.get('artifact_path') if isinstance(result, dict) else None
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'status': 'completed', 'output': str(output),
                      'artifact_path': receipt['artifact_path']}))


if __name__ == '__main__':
    main()
