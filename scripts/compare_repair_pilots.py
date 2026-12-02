"""Compare archived repair runs without running a model or simulator."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sep.repair_comparison import compare_repair_pilots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fields = ("correction_training", "demo_training", "correction_pilot", "demo_pilot",
              "correction_audit", "demo_audit", "protocol")
    for field in fields:
        parser.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(args.output.resolve() == getattr(args, field).resolve() for field in fields):
        parser.error("Choose a separate output path to preserve all source reports")
    inputs, provenance = {}, {}
    for field in fields:
        path = getattr(args, field)
        raw = path.read_bytes()
        inputs[field] = json.loads(raw)
        provenance[field] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    try:
        report = compare_repair_pilots(**inputs)
        code = 0
    except ValueError as exc:
        report = {"kind": "paired_repair_comparison_validation_failed",
                  "design_validated": False,
                  "contrast_qualified_for_physical_slip": False,
                  "qualification_error": str(exc)}
        code = 1
    report["source_files"] = provenance
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "source_files"}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
