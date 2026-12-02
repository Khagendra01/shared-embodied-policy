"""Calibrated visual inverse-dynamics solvability diagnostic (not a policy)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from functools import lru_cache


def _device_signs(observations):
    ratios = {axis: [] for axis in ("x", "y")}
    for obs in observations:
        command = obs["command_numeric_device_axes_m"]
        before, after = obs["eef_before_position_robot_base_xy_m"], obs["eef_after_position_robot_base_xy_m"]
        for i, axis in enumerate(("x", "y")):
            if abs(command[axis]) > 1e-9:
                ratios[axis].append((after[i] - before[i]) / command[axis])
    signs = {}
    for axis, values in ratios.items():
        if not values:
            raise ValueError(f"calibration has no nonzero {axis} command")
        mapped = [1 if value > 0 else -1 for value in values]
        if any(not math.isfinite(value) or abs(abs(value) - 1) > 1e-4 for value in values) or len(set(mapped)) != 1:
            raise ValueError(f"inconsistent {axis} device-axis calibration")
        signs[axis] = mapped[0]
    return signs


def _calibration_map(observations):
    # A local affine map avoids the unstable projective horizon from fitting
    # eight free coefficients to four small, rasterized calibration movements.
    import numpy as np
    points = {}
    for obs in observations:
        for pixel_key, world_key in (("eef_before_pixel_xy", "eef_before_position_robot_base_xy_m"),
                                     ("eef_after_pixel_xy", "eef_after_position_robot_base_xy_m")):
            px, world = obs[pixel_key], obs[world_key]
            points[(round(px[0], 3), round(px[1], 3))] = world
    if len(points) != 4:
        raise ValueError(f"expected four unique calibration positions, got {len(points)}")
    rows, values = [], []
    for (u, v), (x, y) in points.items():
        rows.append([u, v, 1.])
        values.append([x, y])
    coeff, _, rank, _ = np.linalg.lstsq(np.asarray(rows, float), np.asarray(values, float), rcond=None)
    if rank < 3:
        raise ValueError("calibration pixel correspondences are degenerate")
    return coeff[:, 0].tolist() + coeff[:, 1].tolist() + [0., 0.]


def _project(h, pixel):
    u, v = pixel
    denom = h[6]*u + h[7]*v + 1
    if abs(denom) < 1e-10:
        raise ValueError("pixel maps to homography horizon")
    return [(h[0]*u+h[1]*v+h[2])/denom, (h[3]*u+h[4]*v+h[5])/denom]


@lru_cache(maxsize=4096)
def _marker_centroid(path):
    import numpy as np
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    r, g, b = rgb[:,:,0].astype(float), rgb[:,:,1].astype(float), rgb[:,:,2].astype(float)
    mask = (g > 8) & (r/g.clip(1) > 1.25) & (r/g.clip(1) < 1.6) & (g/b.clip(1) > 3.0)
    yy, xx = np.where(mask)
    if len(xx) < 5:
        raise ValueError(f"fewer than five yellow marker pixels in {path}")
    return [float(xx.mean()), float(yy.mean())]


def predict_inverse_command(actor, root):
    """Predict from actor-declared observations and two images only."""
    root = Path(root)
    observations = actor["calibration_observations"]
    # Use identical perception for calibration and query. The stored centroids
    # used a different, evaluator-guided rendering-audit mask.
    perceived = [{**obs,
        "eef_before_pixel_xy": _marker_centroid(root / obs["rgb_before_path"]),
        "eef_after_pixel_xy": _marker_centroid(root / obs["rgb_after_path"])} for obs in observations]
    h = _calibration_map(perceived)
    signs = _device_signs(observations)
    before, after = [_project(h, _marker_centroid(root / rel)) for rel in actor["transition_images"]]
    return [(after[i] - before[i]) / signs[axis] for i, axis in enumerate(("x", "y"))]


def run_calibrated_inverse_baseline(records_path, output_dir) -> dict:
    """Evaluate actual inverse_dynamics JSONL rows, retaining every failure."""
    records_path, output_dir = Path(records_path), Path(output_dir)
    rows = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    results = []
    for row in rows:
        if row.get("record_type") != "inverse_dynamics":
            continue
        item = {"record_id": row.get("record_id"), "split": row.get("split")}
        try:
            pred = predict_inverse_command(row["actor_inputs"], records_path.parent)
            # Evaluator fields are accessed only after the actor-only prediction.
            ev = row["evaluator_only"]
            target_map = ev["numerical_command_device_axes_m"]
            target = [target_map["x"], target_map["y"]]
            error = math.dist(pred, target)
            item.update(prediction_m=pred, target_m=target, error_m=error, within_2cm=error <= .02)
        except Exception as exc:
            item.update(failure=f"{type(exc).__name__}: {exc}")
        results.append(item)
    splits = {}
    for split in sorted({r.get("split") for r in results}):
        group = [r for r in results if r.get("split") == split]
        valid = [r for r in group if "error_m" in r]
        splits[split] = {"records": len(group), "successful": len(valid), "failures": len(group)-len(valid),
            "rmse_m": math.sqrt(sum(r["error_m"]**2 for r in valid)/(2*len(valid))) if valid else None,
            "vector_rmse_m": math.sqrt(sum(r["error_m"]**2 for r in valid)/len(valid)) if valid else None,
            "fraction_error_le_0_02m": sum(r["within_2cm"] for r in valid)/len(group) if group else None}
    report = {"kind": "calibrated_visual_inverse_dynamics_solvability_diagnostic",
        "method_version": "consistent_pixel_affine_v3",
        "method": "Local affine pixel-to-world calibration and observed device-axis signs; yellow EEF centroid from actual PNGs.",
        "assumptions": ["calibration and query share camera and EEF height", "four unique observed planar calibration positions",
            "marker-specific yellow segmentation; no evaluator labels, camera metadata, or target search region in prediction"],
        "not_robot_control": True, "not_neural": True, "rmse_definition": "per-coordinate; missing predictions excluded from RMSE and counted as failures for tolerance rate",
        "splits": splits, "predictions": results}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
