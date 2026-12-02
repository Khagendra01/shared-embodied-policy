"""Write a deterministic analytic camera-frame fixture under artifacts/."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sep.frame_data import write_frame_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/frame-data")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--families", type=int, default=6)
    parser.add_argument("--scenes-per-family", type=int, default=2)
    args = parser.parse_args()
    manifest = write_frame_dataset(args.output, args.seed, args.families, args.scenes_per_family)
    print(f"Wrote {manifest['record_count']} records to {args.output}")


if __name__ == "__main__":
    main()
