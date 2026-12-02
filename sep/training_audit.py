"""Post-training checks for shared-core OpenVLA-OFT artifacts.

The audit performs inference only. It loads the frozen model and the trained
adapter sequentially, so an L40S need only hold one OpenVLA model at a time.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from sep.shared_training import load_manifest, load_shared, predict_worker, score_supervisor


def select_audit_rows(records: Iterable[dict[str, Any]], *, per_role_split: int = 1
                      ) -> dict[str, list[dict[str, Any]]]:
    """Select a bounded, deterministic image-backed fixture per role and split."""
    if type(per_role_split) is not int or per_role_split < 1:
        raise ValueError("per_role_split must be a positive integer")
    selected = {role: [] for role in ("supervisor", "worker")}
    counts: dict[tuple[str, str], int] = {}
    rows = sorted(records, key=lambda r: (r["role"], r["split"], r["episode_id"], r.get("timestep", 0)))
    for row in rows:
        role = row["role"]
        if role not in selected:
            continue
        key = (role, row["split"])
        if counts.get(key, 0) >= per_role_split:
            continue
        if not Path(row["image_path"]).is_file():
            continue
        selected[role].append(row)
        counts[key] = counts.get(key, 0) + 1
    for role in selected:
        if not selected[role]:
            raise ValueError(f"audit needs at least one usable {role} record")
    return selected


def _tensor_state_equal(module: Any, weights_path: Path, torch: Any) -> bool:
    expected = torch.load(weights_path, map_location="cpu", weights_only=True)
    actual = module.state_dict()
    return (actual.keys() == expected.keys() and
            all(torch.equal(actual[name].detach().cpu(), expected[name].detach().cpu())
                for name in actual))


def _state_digest(module: Any) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        raw = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(raw.shape)).encode("ascii"))
        digest.update(raw.view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return digest.hexdigest()


def _device_check(runtime: Any) -> dict[str, Any]:
    import torch
    params = list(runtime.action_head.parameters()) + list(runtime.proprio_projector.parameters())
    devices = sorted({str(p.device) for p in params})
    def on_runtime_device(param: Any) -> bool:
        actual, expected = param.device, runtime.device
        return actual.type == expected.type and (expected.index is None or actual.index == expected.index)
    return {"runtime_device": str(runtime.device), "head_devices": devices,
            "all_components_on_runtime_device": all(on_runtime_device(p) for p in params),
            "cuda_available": bool(torch.cuda.is_available())}


def _forward_rows(runtime: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    import torch
    from PIL import Image
    outputs = {}
    with torch.inference_mode():
        for row in rows:
            with Image.open(row["image_path"]) as image:
                image = image.convert("RGB")
                wrist = None
                if row.get("wrist_image_path"):
                    wrist = Image.open(row["wrist_image_path"]).convert("RGB")
                history = None
                if row.get("actor_history") is not None:
                    history = dict(row["actor_history"])
                    history["_images"] = (
                        Image.open(history["image_path"]).convert("RGB"),
                        Image.open(history["wrist_image_path"]).convert("RGB"))
                key = f"{row['role']}:{row['split']}:{row['episode_id']}:{row['timestep']}"
                if row["role"] == "supervisor":
                    scores = score_supervisor(runtime, image, row["proprio"], row["instruction"],
                                              row["event_type"], wrist,
                                              actor_history=history)
                    if not scores or any(not math.isfinite(float(v)) for v in scores.values()):
                        raise FloatingPointError(f"non-finite supervisor scores for {key}")
                    total = sum(scores.values())
                    if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-4):
                        raise ValueError(f"supervisor scores do not sum to one for {key}: {total}")
                    outputs[key] = {"role": "supervisor", "scores": scores}
                else:
                    actions = predict_worker(runtime, image, row["proprio"], row["instruction"],
                                             wrist, actor_history=history)
                    array = actions.detach().float().cpu().numpy()
                    if array.shape != (8, 7) or not bool(torch.isfinite(actions).all()):
                        raise FloatingPointError(f"invalid worker action prediction for {key}")
                    outputs[key] = {"role": "worker", "actions": array.tolist()}
    return outputs


def _load_heads(runtime: Any, training_dir: Path, *, base: bool, torch: Any) -> None:
    prefix = "base_" if base else ""
    for module, name in ((runtime.action_head, "action_head.pt"),
                         (runtime.proprio_projector, "proprio_projector.pt")):
        path = training_dir / f"{prefix}{name}"
        if not path.is_file():
            raise FileNotFoundError(f"missing {'base ' if base else 'trained '}{name}: {path}")
        module.load_state_dict(torch.load(path, map_location=runtime.device, weights_only=True))


def audit_training_run(checkpoint_path: str, training_dir: str, records_path: str, *,
                       device: str = "cuda", per_role_split: int = 1) -> dict[str, Any]:
    """Compare frozen and reloaded trained inference on real manifest fixtures.

    Runtime dependency imports are intentionally deferred until invocation; the
    manifest and selection contract can be tested with Python's standard library.
    """
    import torch

    artifact_dir = Path(training_dir)
    train_report_path = artifact_dir / "training_report.json"
    if not train_report_path.is_file():
        train_report_path = artifact_dir / "report.json"
    if not train_report_path.is_file():
        raise FileNotFoundError(f"training report not found under {artifact_dir}")
    train_report = json.loads(train_report_path.read_text(encoding="utf-8"))
    optimizer_path = artifact_dir / "optimizer_state.pt"
    if not optimizer_path.is_file():
        raise FileNotFoundError(f"optimizer state not found: {optimizer_path}")
    optimizer_state = torch.load(optimizer_path, map_location="cpu", weights_only=True)
    if optimizer_state.get("step") != train_report.get("steps"):
        raise ValueError("optimizer step metadata does not match the training report")
    if train_report.get("shared_parameter_identity", {}).get("optimizer_deduplicated_by_identity") is not True:
        raise ValueError("training report does not confirm optimizer parameter deduplication")

    records = load_manifest(records_path, validation_workers=8)
    visual = [row for row in records if row["role"] != "language_retention"]
    history_flags = [row.get("actor_history") is not None for row in visual]
    if any(history_flags) and not all(history_flags):
        raise ValueError("visual records must either all include actor_history or none")
    num_images = (4 if history_flags and all(history_flags) else
                  2 if any(row.get("wrist_image_path") for row in visual) else 1)
    if train_report.get("num_images", num_images) != num_images:
        raise ValueError("training report num_images does not match manifest history/images")
    examples = select_audit_rows(records, per_role_split=per_role_split)
    initial_dir = train_report.get("initial_training_dir")
    base_runtime = load_shared(checkpoint_path, device=device, num_images=num_images,
                               lora_path=str(Path(initial_dir) / "shared_adapter") if initial_dir else None)
    if (artifact_dir / "normalization.json").is_file():
        from sep.shared_training import apply_saved_normalization
        apply_saved_normalization(base_runtime, artifact_dir / "normalization.json")
    _load_heads(base_runtime, artifact_dir, base=True, torch=torch)
    base_head_hashes = {"action_head": _state_digest(base_runtime.action_head),
                        "proprio_projector": _state_digest(base_runtime.proprio_projector)}
    base_device = _device_check(base_runtime)
    baseline = _forward_rows(base_runtime, examples["supervisor"] + examples["worker"])
    del base_runtime
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    trained_runtime = load_shared(checkpoint_path, lora_path=str(artifact_dir / "shared_adapter"),
                                  device=device, num_images=num_images)
    heads_equal = {"action_head": _tensor_state_equal(trained_runtime.action_head,
                                                        artifact_dir / "action_head.pt", torch),
                   "proprio_projector": _tensor_state_equal(trained_runtime.proprio_projector,
                                                              artifact_dir / "proprio_projector.pt", torch)}
    if not all(heads_equal.values()):
        raise ValueError("load_shared did not restore the saved trained heads exactly")
    adapter_params = [(name, p) for name, p in trained_runtime.model.named_parameters()
                      if "lora_" in name]
    if not adapter_params or not all(torch.isfinite(p).all() for _, p in adapter_params):
        raise ValueError("reloaded adapter parameters are absent or non-finite")
    adapter_norms = [float(p.detach().float().norm().cpu()) for _, p in adapter_params]
    if not any(norm > 0 for norm in adapter_norms):
        raise ValueError("reloaded adapter contains no nonzero parameters")
    trained_device = _device_check(trained_runtime)
    trained = _forward_rows(trained_runtime, examples["supervisor"] + examples["worker"])
    trained_head_hashes = {"action_head": _state_digest(trained_runtime.action_head),
                           "proprio_projector": _state_digest(trained_runtime.proprio_projector)}
    del trained_runtime
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    comparisons = {}
    for key, before in baseline.items():
        after = trained[key]
        if before["role"] == "supervisor":
            labels = before["scores"].keys()
            comparisons[key] = {"role": "supervisor",
                                "max_probability_delta": max(abs(before["scores"][label] - after["scores"][label])
                                                              for label in labels)}
        else:
            a = torch.tensor(before["actions"], dtype=torch.float32)
            b = torch.tensor(after["actions"], dtype=torch.float32)
            comparisons[key] = {"role": "worker", "mean_absolute_action_delta": float((a - b).abs().mean())}

    training_audit = {
        "checkpoint_path": checkpoint_path, "training_dir": str(artifact_dir),
        "records_path": records_path, "steps": train_report["steps"],
        "num_images": num_images,
        "actor_history_version": "actor_window8_v1" if num_images == 4 else None,
        "optimizer_step": optimizer_state["step"], "seed": train_report.get("seed"),
        "example_counts": {role: len(rows) for role, rows in examples.items()},
        "examples": {role: [f"{role}:{r['split']}:{r['episode_id']}:{r['timestep']}" for r in rows]
                     for role, rows in examples.items()},
        "base_runtime": base_device, "trained_runtime": trained_device,
        "head_reload_exact": heads_equal,
        "head_state_sha256": {"base": base_head_hashes, "trained": trained_head_hashes},
        "adapter_reload": {"parameter_count": len(adapter_params),
                            "nonzero_parameter_count": sum(norm > 0 for norm in adapter_norms),
                            "finite": True},
        "shared_parameter_identity": train_report.get("shared_parameter_identity"),
        "core_gradient_norms_by_role": train_report.get("core_gradient_norms_by_role"),
        "train_loss_mean": train_report.get("train_loss_mean"),
        "heldout_loss_before": train_report.get("heldout_loss_before"),
        "heldout_loss_after": train_report.get("heldout_loss_after"),
        "test_loss_before": train_report.get("test_loss_before"),
        "test_loss_after": train_report.get("test_loss_after"),
        "retention_checks": train_report.get("retention_checks"),
        "frozen_vs_trained_inference": comparisons,
    }
    return training_audit


__all__ = ["audit_training_run", "select_audit_rows"]
