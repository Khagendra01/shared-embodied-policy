"""Frozen-core, train-only linear diagnostic for supervisor features.

This is a feature probe, not joint model training or evidence of rollout benefit.
PyTorch and OpenVLA imports are deliberately lazy so the contract is inspectable
on machines without the training runtime.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from sep.shared_training import (DECISIONS, _model_forward, _normalized_proprio,
                                 _supervisor_prompt, load_manifest, load_shared)

LABELS = tuple(DECISIONS)  # Preserve shared_training insertion order.
RIDGE_LAMBDA = 1.0


def _source_balanced_weights(rows: list[dict[str, Any]]) -> list[float]:
    """Equal total mass per represented class, then equal mass per source."""
    groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        groups[row["decision"]][str(row.get("source", "expert_collection"))].append(i)
    if not groups:
        raise ValueError("at least one training row is required")
    weights = [0.0] * len(rows)
    for by_source in groups.values():
        for indices in by_source.values():
            value = 1.0 / (len(groups) * len(by_source) * len(indices))
            for i in indices:
                weights[i] = value
    return weights


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _component_hashes(directory: Path) -> dict[str, str]:
    result = {}
    for name in ("shared_adapter", "action_head.pt", "proprio_projector.pt", "normalization.json"):
        path = directory / name
        if not path.exists():
            raise FileNotFoundError(f"required frozen-core artifact missing: {path}")
        paths = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for item in paths:
            result[item.relative_to(directory).as_posix()] = _sha256(item)
    return result


def _validate_decoder_mode(decoder_mode: str) -> str:
    if decoder_mode not in {"separate", "unified"}:
        raise ValueError("decoder_mode must be 'separate' or 'unified'")
    return decoder_mode


def _probe_filename(decoder_mode: str) -> str:
    return "unified_probe.pt" if _validate_decoder_mode(decoder_mode) == "unified" else "supervisor_probe.pt"


def score_probe_features(probe: dict[str, Any], feature: Any) -> dict[str, float]:
    """Return softmax probabilities for one extracted feature vector."""
    import torch
    x = torch.as_tensor(feature, dtype=torch.float32, device=probe["mean"].device).reshape(-1)
    z = (x - probe["mean"]) / probe["scale"]
    logits = z @ probe["weight"].T + probe["bias"]
    probabilities = torch.softmax(logits, dim=-1).tolist()
    return {label: float(probabilities[i]) for i, label in enumerate(LABELS)}


def load_supervisor_probe(path: str | Path, device: str = "cpu") -> dict[str, Any]:
    import torch
    probe = torch.load(path, map_location=device, weights_only=True)
    expected = {"weight", "bias", "mean", "scale"}
    if not isinstance(probe, dict) or set(probe) != expected:
        raise ValueError(f"probe must contain exactly {sorted(expected)}")
    weight, bias, mean, scale = (probe[k] for k in ("weight", "bias", "mean", "scale"))
    if not all(isinstance(v, torch.Tensor) and v.is_floating_point() for v in (weight, bias, mean, scale)):
        raise ValueError("probe values must be floating point tensors")
    if weight.ndim != 2 or weight.shape[0] != len(LABELS) or bias.shape != (len(LABELS),):
        raise ValueError("probe classifier has invalid label dimensions")
    if mean.ndim != 1 or scale.shape != mean.shape or weight.shape[1] != mean.numel():
        raise ValueError("probe feature dimensions do not match")
    if not all(torch.isfinite(v).all().item() for v in (weight, bias, mean, scale)) or (scale <= 0).any():
        raise ValueError("probe tensors must be finite and scale positive")
    return {k: v.to(device) for k, v in probe.items()}


def _group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts, correct = Counter(), Counter()
    confusion = {label: Counter() for label in LABELS}
    for row in rows:
        actual, predicted = row["actual"], row["predicted"]
        counts[actual] += 1
        correct[actual] += actual == predicted
        confusion[actual][predicted] += 1
    n = len(rows)
    return {"examples": n, "accuracy": sum(correct.values()) / n if n else None,
            "class_counts": dict(counts), "confusion": {k: dict(v) for k, v in confusion.items()},
            "class_accuracy": {k: (correct[k] / counts[k] if counts[k] else None) for k in LABELS}}


def fit_supervisor_probe(checkpoint_path: str, training_dir: str, records_path: str,
                         output_dir: str, seed: int = 7,
                         decoder_mode: str = "separate") -> dict[str, Any]:
    """Extract frozen last-token features, fit train-only weighted ridge probe, report splits."""
    del seed  # The fixed closed-form fit is deterministic.
    decoder_mode = _validate_decoder_mode(decoder_mode)
    import torch
    from PIL import Image
    from prismatic.vla.constants import IGNORE_INDEX

    training = Path(training_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    before = _component_hashes(training)
    adapter_dst = output / "shared_adapter"
    if training.resolve() != output.resolve():
        if adapter_dst.exists():
            shutil.rmtree(adapter_dst)
        shutil.copytree(training / "shared_adapter", adapter_dst)
        for name in ("action_head.pt", "proprio_projector.pt", "normalization.json"):
            shutil.copy2(training / name, output / name)
        other_probe = "unified_probe.pt" if decoder_mode == "separate" else "supervisor_probe.pt"
        source_other = training / other_probe
        if source_other.is_file():
            shutil.copy2(source_other, output / other_probe)

    manifest_rows = load_manifest(records_path, validation_workers=8)
    rows = [r for r in manifest_rows if r["role"] == "supervisor"]
    train = [r for r in rows if r["split"] == "train"]
    if not train:
        raise ValueError("supervisor probe requires labeled train rows")
    if {r["decision"] for r in train} != set(LABELS):
        raise ValueError("supervisor probe requires all four training decision classes")
    visual = [r for r in manifest_rows if r["role"] != "language_retention"]
    history_flags = [r.get("actor_history") is not None for r in visual]
    if any(history_flags) and not all(history_flags):
        raise ValueError("visual records must either all include actor_history or none")
    num_images = (4 if history_flags and all(history_flags) else
                  2 if any(r.get("wrist_image_path") for r in visual) else 1)
    runtime = load_shared(checkpoint_path, lora_path=str(adapter_dst),
                          num_images=num_images, trainable=False)
    modules = (runtime.model, runtime.action_head, runtime.proprio_projector)
    for module in modules:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    from sep.shared_training import predict_worker
    from sep.unified_policy import _joint_forward
    worker_row = next(r for r in manifest_rows if r["role"] == "worker" and r["split"] == "train")
    worker_image = Image.open(worker_row["image_path"]).convert("RGB")
    worker_wrist = Image.open(worker_row["wrist_image_path"]).convert("RGB") if worker_row.get("wrist_image_path") else None
    worker_history = None
    if worker_row.get("actor_history") is not None:
        worker_history = dict(worker_row["actor_history"])
        worker_history["_images"] = (Image.open(worker_history["image_path"]).convert("RGB"),
                                      Image.open(worker_history["wrist_image_path"]).convert("RGB"))
    with torch.inference_mode():
        worker_before = predict_worker(runtime, worker_image, worker_row["proprio"],
                                      worker_row["instruction"], worker_wrist,
                                      actor_history=worker_history).clone()
        if decoder_mode == "unified":
            joint_before, _ = _joint_forward(runtime, worker_image, worker_row["proprio"],
                worker_row["instruction"], worker_wrist, worker_history, "blocking_checkpoint")
            if not torch.equal(worker_before, joint_before):
                raise AssertionError("joint forward motor output differs from worker prediction")

    features = []
    with torch.inference_mode():
        for row in rows:
            image = Image.open(row["image_path"]).convert("RGB")
            wrist = Image.open(row["wrist_image_path"]).convert("RGB") if row.get("wrist_image_path") else None
            history = None
            if row.get("actor_history") is not None:
                history = dict(row["actor_history"])
                history["_images"] = (Image.open(history["image_path"]).convert("RGB"),
                                      Image.open(history["wrist_image_path"]).convert("RGB"))
            if decoder_mode == "unified":
                _, feature = _joint_forward(runtime, image, row["proprio"], row["instruction"],
                    wrist, history, row["event_type"])
                features.append(feature.detach().float().cpu())
            else:
                output_model, input_ids, labels, _ = _model_forward(
                    runtime, image, wrist, _normalized_proprio(runtime, row["proprio"]),
                    _supervisor_prompt(row["instruction"], row["event_type"], history), history)
                # _tokenize constructs IGNORE_INDEX at every prefix position; assert
                # no target tokens were supplied to the multimodal forward pass.
                if labels.nelement() == 0 or (labels != IGNORE_INDEX).any().item():
                    raise AssertionError("probe label inputs must be entirely ignored")
                features.append(output_model.hidden_states[-1][0, -1, :].detach().float().cpu())
    x_all = torch.stack(features)
    train_indices = [i for i, row in enumerate(rows) if row["split"] == "train"]
    x = x_all[train_indices]
    y = torch.tensor([LABELS.index(rows[i]["decision"]) for i in train_indices], dtype=torch.long)
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(0.01)
    z = (x - mean) / scale

    # Each class has equal total weight, then each source within a class has equal weight.
    sample_weights = torch.tensor(_source_balanced_weights(train), dtype=torch.float32)
    design = torch.cat([z, torch.ones((z.shape[0], 1), dtype=z.dtype)], dim=1)
    targets = torch.nn.functional.one_hot(y, num_classes=len(LABELS)).float()
    weighted_design = design * sample_weights.sqrt().unsqueeze(1)
    weighted_targets = targets * sample_weights.sqrt().unsqueeze(1)
    gram = weighted_design @ weighted_design.T
    dual = torch.linalg.solve(gram + RIDGE_LAMBDA * torch.eye(len(train)), weighted_targets)
    coefficients = weighted_design.T @ dual
    weight, bias = coefficients[:-1].T.contiguous(), coefficients[-1].contiguous()
    probe = {"weight": weight.cpu(), "bias": bias.cpu(), "mean": mean.cpu(), "scale": scale.cpu()}
    probe_path = output / _probe_filename(decoder_mode)
    torch.save(probe, probe_path)
    if decoder_mode == "unified":
        runtime.unified_probe = load_supervisor_probe(probe_path, runtime.device)
        loaded_probe = runtime.unified_probe
    else:
        runtime.supervisor_probe = load_supervisor_probe(probe_path, runtime.device)
        loaded_probe = runtime.supervisor_probe
    with torch.inference_mode():
        worker_after = predict_worker(runtime, worker_image, worker_row["proprio"],
                                     worker_row["instruction"], worker_wrist,
                                     actor_history=worker_history)
    if not torch.equal(worker_before, worker_after):
        raise AssertionError("worker output changed after attaching frozen supervisor probe")
    if decoder_mode == "unified":
        with torch.inference_mode():
            joint_after, _ = _joint_forward(runtime, worker_image, worker_row["proprio"],
                worker_row["instruction"], worker_wrist, worker_history, "blocking_checkpoint")
        if not torch.equal(worker_after, joint_after):
            raise AssertionError("joint forward motor output changed after attaching unified probe")
    reloaded_probs = score_probe_features(loaded_probe, x_all[0])
    original_probs = score_probe_features(probe, x_all[0])
    if max(abs(reloaded_probs[k] - original_probs[k]) for k in LABELS) > 1e-5:
        raise AssertionError("saved supervisor probe scores did not reload consistently")

    predictions = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            probs = score_probe_features(probe, x_all[i])
            predictions.append({"split": row["split"], "source": str(row.get("source", "expert_collection")),
                                "actual": row["decision"], "predicted": max(probs, key=probs.get),
                                "probabilities": probs})
    split_metrics = {split: _group_metrics([r for r in predictions if r["split"] == split])
                     for split in ("train", "dev", "test")}
    source_metrics = {source: _group_metrics([r for r in predictions if r["source"] == source])
                      for source in sorted({r["source"] for r in predictions})}
    after = _component_hashes(output)
    if before != after:
        raise AssertionError("copied frozen-core component bytes changed")
    report = {"kind": "frozen_supervisor_linear_probe", "decoder_mode": decoder_mode,
              "labels": list(LABELS),
              "feature": ("worker prefix last hidden state plus checkpoint event bit"
                          if decoder_mode == "unified" else "last hidden state at final prefix token"),
              "feature_dimension": int(x.shape[1]),
              "ridge_lambda": RIDGE_LAMBDA, "training_examples": len(train),
              "training_example_accuracy": split_metrics["train"]["accuracy"],
              "splits": split_metrics, "sources": source_metrics,
              "sources_by_split": {split: {source: _group_metrics([r for r in predictions
                  if r["split"] == split and r["source"] == source]) for source in source_metrics}
                  for split in split_metrics},
              "source_training_dir": training_dir, "records_path": records_path,
              "training_rows_only_in_fit": True, "core_parameters_trainable": False,
              "num_images": num_images,
              "actor_history_version": "actor_window8_v1" if num_images == 4 else None,
              "core_components_byte_identical": True,
              "worker_prediction_unchanged_after_probe_attachment": True,
              "probe_reload_score_tolerance": 1e-5,
              "core_component_sha256": before,
              "claims": "Frozen-core feature diagnostic only; no joint training or closed-loop supervisor benefit established.",
              "predictions": predictions, "probe_path": str(probe_path)}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
