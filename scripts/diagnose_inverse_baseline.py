"""CPU-only pixel-evidence diagnosis for the calibrated inverse baseline."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if modal.is_local():
    from scripts.research import research_image, source_lock
    image = research_image(source_lock) if source_lock else None
else:
    image = None
data = modal.Volume.from_name("sep-data")
results = modal.Volume.from_name("sep-results", version=2)

app = modal.App("sep-inverse-baseline-diagnostic")


@app.function(image=image,
              timeout=300, retries=0, max_containers=1, memory=4096,
              volumes={"/data": data, "/results": results})
def diagnose(records_path: str = "/data/rendered-frames-8b97fb889ecf/records.jsonl"):
    import math
    import uuid
    from collections import defaultdict
    import numpy as np
    from PIL import Image

    from sep.calibrated_inverse_baseline import (
        _calibration_map, _marker_centroid, _project, _device_signs,
        predict_inverse_command,
    )
    from sep.source_snapshot import snapshot_sources

    data.reload()
    results.reload()
    records_file = Path(records_path)
    if not records_path.startswith("/data/") or ".." in records_file.parts:
        raise ValueError("Expected rendered-frame records under /data")
    root = records_file.parent
    destination = Path("/results") / ("inverse-affine-diagnostic-" + uuid.uuid4().hex[:12])
    destination.mkdir(parents=True)
    snapshot_sources(destination / "source", __file__)
    by_family: dict[str, dict] = defaultdict(lambda: {
        "records": 0, "calibration_residuals_px": [], "observed_delta_residuals_px": [],
        "command_errors_m": [], "marker_counts": [], "suspicious_masks": 0,
    })
    rows = []
    diagnostic_frames = []

    def mask_stats(path: Path):
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        r, g, b = rgb[:, :, 0].astype(float), rgb[:, :, 1].astype(float), rgb[:, :, 2].astype(float)
        mask = (g > 8) & (r / g.clip(1) > 1.25) & (r / g.clip(1) < 1.6) & (g / b.clip(1) > 3.0)
        yy, xx = np.where(mask)
        if len(xx) == 0:
            return {"count": 0, "bbox": None, "centroid": None, "touches_border": False}
        return {"count": int(len(xx)), "bbox": [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())],
                "centroid": [float(xx.mean()), float(yy.mean())],
                "touches_border": bool(xx.min() == 0 or yy.min() == 0 or xx.max() == rgb.shape[1]-1 or yy.max() == rgb.shape[0]-1)}

    for row in (json.loads(line) for line in records_file.read_text().splitlines() if line.strip()):
        if row.get("record_type") != "inverse_dynamics":
            continue
        actor, evaluator = row["actor_inputs"], row["evaluator_only"]
        family = row.get("scene_family", "unknown")
        bucket = by_family[family]
        bucket["records"] += 1
        calibration_residuals = []
        for observation in actor["calibration_observations"]:
            for key, image_key in (("eef_before_pixel_xy", "rgb_before_path"),
                                   ("eef_after_pixel_xy", "rgb_after_path")):
                image_path = root / observation[image_key]
                detected = _marker_centroid(image_path)
                declared = observation[key]
                calibration_residuals.append(math.dist(detected, declared))
        bucket["calibration_residuals_px"].extend(calibration_residuals)

        before_path, after_path = [root / p for p in actor["transition_images"]]
        before, after = _marker_centroid(before_path), _marker_centroid(after_path)
        observed_delta = evaluator["observed_pixel_delta"]
        pixel_residual = [after[i] - before[i] - observed_delta[i] for i in range(2)]
        bucket["observed_delta_residuals_px"].append(math.hypot(*pixel_residual))
        for frame_path in (before_path, after_path):
            stats = mask_stats(frame_path)
            bucket["marker_counts"].append(stats["count"])
            if stats["count"] < 5 or stats["count"] > 1500 or stats["touches_border"]:
                bucket["suspicious_masks"] += 1

        predicted = predict_inverse_command(actor, root)
        target_map = evaluator["numerical_command_device_axes_m"]
        target = [target_map["x"], target_map["y"]]
        error = math.dist(predicted, target)
        bucket["command_errors_m"].append(error)
        calibration_actual = []
        for observation in actor["calibration_observations"]:
            calibration_actual.append({"before": _marker_centroid(root / observation["rgb_before_path"]),
                                       "after": _marker_centroid(root / observation["rgb_after_path"])})
        result = {
            "record_id": row.get("record_id"), "family": family, "split": row.get("split"),
            "condition": row.get("condition"), "prediction_m": predicted, "target_m": target,
            "command_error_m": error,
            "actual_transition_centroids_px": {"before": before, "after": after},
            "evaluator_observed_pixel_delta_debug_only": observed_delta,
            "pixel_delta_residual_px_debug_only": pixel_residual,
            "calibration_actual_centroids_px": calibration_actual,
            "calibration_declared_centroids_px": [[o["eef_before_pixel_xy"], o["eef_after_pixel_xy"]]
                                                   for o in actor["calibration_observations"]],
        }
        rows.append(result)
        diagnostic_frames.append((error, row.get("record_id", "record"), before_path, after_path))

    family_report = {}
    for family, values in sorted(by_family.items()):
        def summary(numbers):
            return {"mean": float(np.mean(numbers)) if numbers else None,
                    "median": float(np.median(numbers)) if numbers else None,
                    "p90": float(np.percentile(numbers, 90)) if numbers else None,
                    "max": float(np.max(numbers)) if numbers else None}
        family_report[family] = {
            "records": values["records"],
            "calibration_centroid_residual_px": summary(values["calibration_residuals_px"]),
            "observed_query_delta_residual_px_debug_only": summary(values["observed_delta_residuals_px"]),
            "command_error_m": summary(values["command_errors_m"]),
            "marker_mask_pixel_count": summary(values["marker_counts"]),
            "suspicious_marker_masks": values["suspicious_masks"],
        }
    worst = sorted(rows, key=lambda r: r["command_error_m"], reverse=True)[:10]
    selected_ids = {r["record_id"] for r in worst[:2]}
    examples = []
    for err, record_id, before_path, after_path in diagnostic_frames:
        if record_id not in selected_ids:
            continue
        prefix = f"debug-{record_id}"
        bstats, astats = mask_stats(before_path), mask_stats(after_path)
        shutil_paths = []
        for label, source in (("before", before_path), ("after", after_path)):
            dest = destination / f"{prefix}-{label}.png"
            Image.open(source).convert("RGB").save(dest)
            shutil_paths.append(str(dest))
        examples.append({"record_id": record_id, "command_error_m": err,
                         "before_mask": bstats, "after_mask": astats,
                         "files": shutil_paths})

    report = {
        "kind": "inverse_affine_pixel_evidence_diagnostic",
        "records_path": records_path,
        "families": family_report,
        "worst_10_command_errors": worst,
        "representative_debug_pngs": examples,
        "interpretation_limits": "Evaluator pixel deltas and command labels are used only after actor-only predictions, for diagnosis. Pixel evidence is not an actor input and no prediction was corrected with evaluator data.",
        "mask_heuristic": "Yellow-marker mask count <5, >1500, or touching image border is flagged; these are review cues, not proof of occlusion.",
    }
    report["artifact_path"] = str(destination)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    results.commit()
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.local_entrypoint()
def main(records: str = "/data/rendered-frames-8b97fb889ecf/records.jsonl"):
    diagnose.remote(records)
