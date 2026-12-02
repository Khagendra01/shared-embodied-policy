"""Read-only train-row diagnostic for a loaded visual worker runtime."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(prediction: list[list[float]], target: list[list[float]]) -> dict[str, Any]:
    errors = [[abs(float(p) - float(t)) for p, t in zip(pr, tr)]
              for pr, tr in zip(prediction, target)]
    if len(prediction) != 8 or len(target) != 8 or any(len(row) != 7 for row in prediction + target):
        raise ValueError("worker predictions and labels must each have shape 8x7")
    if not all(math.isfinite(value) for rows in (prediction, target) for row in rows for value in row):
        raise ValueError("worker predictions or labels contain non-finite values")
    first = sum(errors[0]) / 7
    coordinate_mae = [sum(row[c] for row in errors) / 8 for c in range(7)]
    target_values = [target[t][c] for t in range(8) for c in range(3) if abs(target[t][c]) >= .05]
    predicted_values = [prediction[t][c] for t in range(8) for c in range(3) if abs(target[t][c]) >= .05]
    sign_matches = sum((p > 0) == (y > 0) for p, y in zip(predicted_values, target_values))
    gripper_matches = sum((p < .5) == (y < .5)
                          for pr, tr in zip(prediction, target) for p, y in [(pr[6], tr[6])])
    return {
        "mae_all_8x7": sum(sum(row) for row in errors) / 56,
        "mae_first_step_7": first,
        "mae_by_coordinate": coordinate_mae,
        "translation_sign_agreement": (sign_matches / len(target_values) if target_values else None),
        "translation_sign_count": len(target_values),
        "gripper_binary_command_agreement": gripper_matches / 8,
        "gripper_binary_count": 8,
        "mean_abs_rotation_prediction": sum(abs(prediction[t][c]) for t in range(8) for c in range(3, 6)) / 24,
        "mean_abs_rotation_target": sum(abs(target[t][c]) for t in range(8) for c in range(3, 6)) / 24,
    }


def audit_worker_fit(runtime: Any, records_path: str | Path, output_dir: str | Path) -> dict:
    """Compare loaded worker outputs with exactly the qualified training labels.

    This diagnostic performs inference only. It does not optimize or mutate
    model parameters, and its results describe train-state fit rather than
    closed-loop competence.
    """
    import numpy as np
    import torch
    from PIL import Image
    from sep.shared_training import load_manifest, predict_worker

    source_path = Path(records_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = load_manifest(source_path, validation_workers=8)
    rows = [row for row in records if row.get("split") == "train" and row.get("role") == "worker"]
    if len(rows) != 34:
        raise ValueError(f"expected exactly 34 train worker rows, found {len(rows)}")
    if getattr(runtime, "num_images", None) != 4:
        raise ValueError("worker-fit audit requires the four-image history runtime")

    all_predictions: list[list[list[float]]] = []
    all_targets: list[list[list[float]]] = []
    per_source: dict[str, dict[str, Any]] = {}
    details: list[dict[str, Any]] = []
    latencies: list[float] = []
    device = runtime.device
    with torch.inference_mode():
        for row in rows:
            with Image.open(row["image_path"]) as im:
                image = im.convert("RGB")
            wrist_path = row.get("wrist_image_path")
            if not wrist_path:
                raise ValueError(f"worker row {row['episode_id']}:{row['timestep']} has no wrist image")
            with Image.open(wrist_path) as im:
                wrist = im.convert("RGB")
            history_meta = row.get("actor_history")
            if not isinstance(history_meta, dict):
                raise ValueError(f"worker row {row['episode_id']}:{row['timestep']} has no actor history")
            history = dict(history_meta)
            for key in ("image_path", "wrist_image_path"):
                with Image.open(history[key]) as im:
                    if key == "image_path":
                        past_primary = im.convert("RGB")
                    else:
                        past_wrist = im.convert("RGB")
            history["_images"] = (past_primary, past_wrist)
            if hasattr(device, "type") and device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            output = predict_worker(runtime, image, row["proprio"], row["instruction"], wrist,
                                    actor_history=history)
            if hasattr(device, "type") and device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append(time.perf_counter() - started)
            prediction = np.asarray(output.detach().float().cpu(), dtype=float)
            target = np.asarray(row["normalized_actions"], dtype=float)
            if prediction.shape != (8, 7) or not np.isfinite(prediction).all():
                raise ValueError(f"worker prediction for {row['episode_id']}:{row['timestep']} is not finite 8x7")
            prediction_list, target_list = prediction.tolist(), target.tolist()
            metrics = _metrics(prediction_list, target_list)
            source = str(row.get("source", "expert_collection"))
            all_predictions.append(prediction_list)
            all_targets.append(target_list)
            group = per_source.setdefault(source, {"count": 0, "predictions": [], "targets": []})
            group["count"] += 1
            group["predictions"].append(prediction_list)
            group["targets"].append(target_list)
            details.append({"episode_id": row["episode_id"], "timestep": row["timestep"],
                            "source": source, "metrics": metrics,
                            "prediction_normalized": prediction_list,
                            "target_normalized": target_list})

    def aggregate(predictions: list[list[list[float]]], targets: list[list[list[float]]]) -> dict[str, Any]:
        flat_p = [step for chunk in predictions for step in chunk]
        flat_t = [step for chunk in targets for step in chunk]
        errors = [[abs(p - t) for p, t in zip(pr, tr)] for pr, tr in zip(flat_p, flat_t)]
        sign_pairs = [(flat_p[i][c], flat_t[i][c]) for i in range(len(flat_t))
                      for c in range(3) if abs(flat_t[i][c]) >= .05]
        grip_matches = sum((pr[6] < .5) == (tr[6] < .5) for pr, tr in zip(flat_p, flat_t))
        return {
            "count": len(predictions),
            "mae_all_8x7": sum(sum(row) for row in errors) / max(1, len(errors) * 7),
            "mae_first_step_7": (sum(errors[i][c] for i in range(0, len(errors), 8) for c in range(7)) /
                                  max(1, len(predictions) * 7)),
            "mae_by_coordinate": [sum(row[c] for row in errors) / max(1, len(errors)) for c in range(7)],
            "translation_sign_agreement": (sum((p > 0) == (t > 0) for p, t in sign_pairs) / len(sign_pairs)
                                           if sign_pairs else None),
            "translation_sign_count": len(sign_pairs),
            "gripper_binary_command_agreement": grip_matches / max(1, len(flat_t)),
            "gripper_binary_count": len(flat_t),
            "mean_abs_rotation_prediction": sum(abs(row[c]) for row in flat_p for c in range(3, 6)) / max(1, len(flat_p) * 3),
            "mean_abs_rotation_target": sum(abs(row[c]) for row in flat_t for c in range(3, 6)) / max(1, len(flat_t) * 3),
        }

    grouped_metrics = {}
    for source, group in per_source.items():
        grouped_metrics[source] = aggregate(group.pop("predictions"), group.pop("targets"))
    try:
        dtype = str(next(runtime.model.parameters()).dtype)
    except (AttributeError, StopIteration, TypeError):
        dtype = "unavailable"
    manifest_path = source_path.parent / "manifest.json"
    manifest_info = {}
    if manifest_path.is_file():
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("kind", "counts", "history_steps", "num_images", "normalization_key",
                    "train_eligible", "success_count", "episode_count"):
            if key in raw_manifest:
                manifest_info[key] = raw_manifest[key]
    report = {
        "kind": "custom_cup_worker_train_fit_audit",
        "records_path": str(source_path.absolute()),
        "records_sha256": _sha256(source_path),
        "train_worker_count": len(rows),
        "source_counts": {source: group["count"] for source, group in per_source.items()},
        "manifest_metadata": manifest_info,
        "overall": aggregate(all_predictions, all_targets),
        "by_source": grouped_metrics,
        "prediction_seconds": latencies,
        "mean_prediction_seconds": sum(latencies) / len(latencies),
        "runtime_device": str(device),
        "gpu_name": (torch.cuda.get_device_name(device) if torch.cuda.is_available() and
                     hasattr(device, "type") and device.type == "cuda" else None),
        "dtype": dtype,
        "num_images": runtime.num_images,
        "history_steps": 8,
        "rows": details,
        "optimizer_updates": 0,
        "interpretation_limit": "Training-row fit diagnostic only; not physical efficacy, closed-loop competence, or generalization evidence.",
        "artifact_path": str(out.absolute()),
    }
    (out / "worker-fit-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


__all__ = ["audit_worker_fit"]
