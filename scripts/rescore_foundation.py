"""Audit explicit answer parsing from saved generations without running a model."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sep.qwen_foundation import _summary, parse_generated_choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Preserve the original report: choose a different output path")
    source_bytes = args.source.read_bytes()
    report = json.loads(source_bytes)
    for group in report["groups"].values():
        for row in group["rows"]:
            for variant in ("real", "blank"):
                row[variant]["generated_choice"] = parse_generated_choice(row[variant]["generated_text"])
            row["generated_correct"] = row["real"]["generated_choice"] == row["label"]
            row["blank_generated_correct"] = row["blank"]["generated_choice"] == row["label"]
        group.update(_summary(group["rows"]))
    report["postprocess_audit"] = {
        "source_report": str(args.source),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "parser_source": inspect.getsource(parse_generated_choice),
        "inference_rerun": False,
        "prompts_or_generations_changed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name, group in report["groups"].items():
        print(name, {key: value for key, value in group.items() if key != "rows"})


if __name__ == "__main__":
    main()
