"""Atomic save/load helpers for resumable shared-worker training."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any


COMPLETION_MARKER = "COMPLETE"
METADATA_NAME = "metadata.json"
STATE_NAME = "training_state.pt"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_resume_metadata(actual: dict, expected: dict) -> None:
    """Reject any resume whose training data or settings differ."""
    if not isinstance(actual, dict) or actual != expected:
        differences = sorted(key for key in set(actual or {}) | set(expected)
                             if (actual or {}).get(key) != expected.get(key))
        raise ValueError(f"resume checkpoint metadata mismatch: {differences}")


def load_checkpoint(checkpoint_dir: str | Path, expected_metadata: dict, *, torch_module=None):
    path = Path(checkpoint_dir)
    if not path.is_dir() or not (path / COMPLETION_MARKER).is_file():
        raise ValueError(f"resume checkpoint is incomplete: {path}")
    try:
        metadata = json.loads((path / METADATA_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"resume checkpoint has invalid metadata: {path}") from exc
    completed_updates = metadata.pop("completed_updates", None)
    validate_resume_metadata(metadata, expected_metadata)
    try:
        step_in_name = int(path.name.removeprefix("step-"))
    except ValueError as exc:
        raise ValueError("resume checkpoint directory must be named step-NNNNNN") from exc
    if not path.name.startswith("step-") or completed_updates != step_in_name:
        raise ValueError("resume checkpoint completed-update metadata does not match directory")
    required = (path / STATE_NAME, path / "action_head.pt", path / "proprio_projector.pt",
                path / "normalization.json")
    adapter = path / "shared_adapter"
    if any(not item.is_file() for item in required) or not adapter.is_dir() or not any(adapter.iterdir()):
        raise ValueError("resume checkpoint is missing required model/state files")
    if torch_module is None:
        import torch as torch_module
    try:
        state = torch_module.load(path / STATE_NAME, map_location="cpu", weights_only=False)
    except TypeError:  # Older PyTorch versions do not accept weights_only.
        state = torch_module.load(path / STATE_NAME, map_location="cpu")
    if not isinstance(state, dict) or state.get("completed_updates") != step_in_name:
        raise ValueError("resume checkpoint state is missing or inconsistent")
    return path, metadata, state


def save_checkpoint(checkpoint_root: str | Path, completed_updates: int, metadata: dict,
                    state: dict, *, model: Any, action_head: Any,
                    proprio_projector: Any, normalization: dict,
                    checkpoint_commit=None) -> Path:
    """Write a complete checkpoint to a temp directory, then atomically publish it."""
    if type(completed_updates) is not int or completed_updates < 1:
        raise ValueError("completed_updates must be a positive integer")
    root = Path(checkpoint_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"step-{completed_updates:06d}"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite immutable resume checkpoint {destination}")
    temp = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=root))
    meta = dict(metadata)
    meta["completed_updates"] = completed_updates
    checkpoint_state = dict(state)
    checkpoint_state["completed_updates"] = completed_updates
    try:
        model.save_pretrained(temp / "shared_adapter")
        import torch
        torch.save(action_head.state_dict(), temp / "action_head.pt")
        torch.save(proprio_projector.state_dict(), temp / "proprio_projector.pt")
        (temp / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n",
                                                   encoding="utf-8")
        torch.save(checkpoint_state, temp / STATE_NAME)
        (temp / METADATA_NAME).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n",
                                           encoding="utf-8")
        # Completion is written last inside the temporary directory; rename
        # publishes a complete immutable checkpoint in one filesystem operation.
        (temp / COMPLETION_MARKER).write_text("complete\n", encoding="utf-8")
        os.replace(temp, destination)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    if checkpoint_commit is not None:
        checkpoint_commit()
    return destination


def capture_rng_state(*, local_rng, sampler, torch_module, numpy_module) -> dict:
    state = {
        "python_global": __import__("random").getstate(),
        "python_local": local_rng.getstate(),
        "numpy_global": numpy_module.random.get_state(),
        "torch_cpu": torch_module.get_rng_state(),
        "torch_cuda": torch_module.cuda.get_rng_state_all() if torch_module.cuda.is_available() else [],
        "supervisor_sampler": sampler.state_dict() if sampler is not None else None,
    }
    return state


def restore_rng_state(state: dict, *, local_rng, sampler, torch_module, numpy_module) -> None:
    import random
    random.setstate(state["python_global"])
    local_rng.setstate(state["python_local"])
    numpy_module.random.set_state(state["numpy_global"])
    torch_module.set_rng_state(state["torch_cpu"])
    if torch_module.cuda.is_available() and state.get("torch_cuda"):
        torch_module.cuda.set_rng_state_all(state["torch_cuda"])
    if sampler is not None:
        sampler_state = state.get("supervisor_sampler")
        if sampler_state is None:
            raise ValueError("resume checkpoint has no supervisor sampler state")
        sampler.load_state_dict(sampler_state)


__all__ = ["COMPLETION_MARKER", "file_sha256", "validate_resume_metadata",
           "load_checkpoint", "save_checkpoint", "capture_rng_state", "restore_rng_state"]
