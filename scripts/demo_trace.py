"""Write a synthetic executor trace, without importing ML libraries."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sep.runtime import demo_episode

if __name__ == "__main__":
    destination = Path("artifacts/demo-trace.jsonl")
    destination.parent.mkdir(exist_ok=True)
    destination.write_text("".join(json.dumps(row) + "\n" for row in demo_episode()))
    print(destination)
