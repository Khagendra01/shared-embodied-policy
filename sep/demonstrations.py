"""Explicit controller/dataset conversions and episode-level collection splits."""
from __future__ import annotations

import hashlib
import math
from typing import Iterable


def vector(value: Iterable[float], size: int) -> list[float]:
    result = [float(x) for x in value]
    if len(result) != size or not all(math.isfinite(x) for x in result):
        raise ValueError(f"Expected {size} finite values")
    return result


def normalize_controller_action(action, stats: dict) -> list[float]:
    """Invert OFT's deployment conversion and apply its saved quantile bounds.

    The first six controller values are already normalized OSC commands, not
    meters/radians. The gripper is -1=open/+1=close in the simulator and
    1=open/0=close in the dataset. Quantile normalization follows the saved mask.
    """
    values = vector(action, 7)
    values[-1] = (1.0 - values[-1]) / 2.0
    low, high = vector(stats["q01"], 7), vector(stats["q99"], 7)
    mask = stats.get("mask", [True] * 7)
    if len(mask) != 7:
        raise ValueError("Action normalization mask must have seven entries")
    result = []
    for x, lo, hi, use in zip(values, low, high, mask):
        if use:
            if hi <= lo:
                raise ValueError("Invalid action quantile range")
            result.append(max(-1.0, min(1.0, 2.0 * (x - lo) / (hi - lo) - 1.0)))
        else:
            result.append(x)
    return result


def cup_normalization() -> dict:
    """Fixed physical bounds; no held-out demonstrations enter these scales.

    OFT's original rotation quantiles would clip the oracle's wrist turns.
    Interface names q01/q99 are retained, but these are declared bounds,
    not empirical quantiles. Fine-tuned heads must use these saved scales.
    """
    return {"action": {"q01": [-1.] * 6 + [0.], "q99": [1.] * 7,
                       "mask": [True] * 6 + [False]},
            "proprio": {"q01": [-1., -1., 0.] + [-2 * math.pi] * 3 + [-.05, -.05],
                        "q99": [1., 1., 2.] + [2 * math.pi] * 3 + [.05, .05],
                        "mask": [True] * 8},
            "source": "declared_controller_and_workspace_bounds; not empirical quantiles"}


def denormalize_controller_action(action, stats: dict) -> list[float]:
    values = vector(action, 7)
    result = [((x + 1.0) / 2.0 * (hi - lo) + lo) if use else x
              for x, lo, hi, use in zip(values, stats["q01"], stats["q99"], stats.get("mask", [True] * 7))]
    result[-1] = 1.0 - 2.0 * result[-1]
    return result


def family_split(family_id: str, seed: int = 7) -> str:
    """Stable assignment of whole scene families; never split adjacent frames."""
    number = int.from_bytes(hashlib.sha256(f"{seed}:{family_id}".encode()).digest()[:8], "big") % 10
    return "train" if number < 6 else "dev" if number < 8 else "test"


def chunk_actions(actions: list[list[float]], start: int, length: int = 8) -> tuple[list[list[float]], int]:
    if not actions or not 0 <= start < len(actions) or length < 1:
        raise ValueError("Invalid action chunk request")
    selected = [vector(a, 7) for a in actions[start:start + length]]
    valid = len(selected)
    return selected + [selected[-1][:] for _ in range(length - valid)], valid


def expert_chunk_eligible(transitions: list[dict], index: int, control_start: int,
                          stride: int = 8, length: int = 8) -> bool:
    """Only expert control after executor-managed reset settling is learnable."""
    sequence = transitions[index:index + length]
    return bool(index >= control_start and (index - control_start) % stride == 0 and
                len(sequence) == length and all(row.get("action_source") == "expert" and
                row["phase"] != "initial_settle" for row in sequence))


def retained_language_examples() -> list[dict]:
    """Small original retention smoke set; not a general capability benchmark."""
    pairs = [
        ("What is two plus three?", "Five."),
        ("How many days are in a week?", "Seven."),
        ("Name a primary color.", "Red."),
        ("What animal says meow?", "A cat."),
        ("What is the opposite of hot?", "Cold."),
        ("Complete the phrase: good morning and good", "Night."),
        ("What do people use to write on paper?", "A pen."),
        ("What is ten minus four?", "Six."),
        ("Name a fruit.", "An apple."),
        ("What do plants need to grow?", "Water and sunlight."),
        ("What shape has three sides?", "A triangle."),
        ("What do you call frozen water?", "Ice."),
        ("What is the opposite of empty?", "Full."),
        ("Name a musical instrument.", "A piano."),
        ("What number comes after eight?", "Nine."),
        ("What do you wear on your feet?", "Shoes."),
        ("Name a season.", "Summer."),
        ("What is three times three?", "Nine."),
        ("What do bees produce?", "Honey."),
        ("What is the opposite of asleep?", "Awake."),
    ]
    records = [{"episode_id": f"retention-{i:02d}", "timestep": 0,
             "family_id": "retention-training-only",
             "role": "language_retention", "prompt": prompt, "answer": answer,
             "split": "train", "source": "original_retention_smoke_examples"}
            for i, (prompt, answer) in enumerate(pairs)]
    heldout = {
        "dev": [("What is the opposite of day?", "Night."),
                ("How many wheels does a bicycle have?", "Two."),
                ("What shape has four equal sides?", "A square."),
                ("What color is a ripe banana?", "Yellow."),
                ("What do birds use to fly?", "Wings.")],
        "test": [("What is the opposite of fast?", "Slow."),
                 ("How many months are in a year?", "Twelve."),
                 ("What do you use to measure temperature?", "A thermometer."),
                 ("What is five plus five?", "Ten."),
                 ("Name a planet in our solar system.", "Earth.")],
    }
    for split, questions in heldout.items():
        records.extend({"episode_id": f"retention-{split}-{i:02d}", "timestep": 0,
                        "family_id": f"retention-{split}", "role": "language_retention",
                        "prompt": prompt, "answer": answer, "split": split,
                        "source": "original_retention_smoke_examples"}
                       for i, (prompt, answer) in enumerate(questions))
    return records
