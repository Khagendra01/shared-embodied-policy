"""Capture model-visible cup/tray framing for the registered camera variants.

This is a bounded visual diagnostic, not a policy or effectiveness experiment.
Simulator and image dependencies are imported only when capture is requested.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


FAMILIES = ("train", "dev", "test")
CAMERA_MODELS = ("pan_both_v1", "orbit_external_v2")


def _model_visible_224(pixels: Any, resize_image_for_policy: Any,
                       center_crop_image: Any) -> Any:
    """Apply the same 180-degree collection view, 224 resize, then 90% crop.

    The pinned upstream crop helper also resizes its result to 224 pixels.
    """
    import numpy as np
    from PIL import Image

    collected = resize_image_for_policy(np.asarray(pixels)[::-1, ::-1], 224)
    return center_crop_image(Image.fromarray(np.asarray(collected)).convert("RGB")).convert("RGB")


def capture_camera_inputs(output_dir: str | Path) -> dict[str, Any]:
    """Capture all six family × camera-model actor inputs after 30 settling steps.

    Writes agent-view and wrist PNGs plus ``camera_diagnostics.json`` under the
    requested directory. Each environment is closed even if capture fails.
    """
    import numpy as np
    import imageio.v2 as imageio

    from experiments.robot.openvla_utils import center_crop_image, resize_image_for_policy
    from sep.cup_env import CupToTrayEnv

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    action = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]

    for family in FAMILIES:
        for camera_model in CAMERA_MODELS:
            env = CupToTrayEnv(family, 0, "clean", resolution=256,
                               camera_model=camera_model)
            key = f"{family}-{camera_model}"
            try:
                obs = env.reset(seed=0, condition="clean")
                for _ in range(30):
                    obs, _, _, _ = env.step(action)
                # Force a fresh simulator camera update after settling.
                env._raw_obs = env._base_env()._get_observations(force_update=True)
                obs = env._actor_observation()
                images = {
                    "agentview": _model_visible_224(obs["agentview_image"],
                                                    resize_image_for_policy,
                                                    center_crop_image),
                    "wrist": _model_visible_224(obs["robot0_eye_in_hand_image"],
                                                resize_image_for_policy,
                                                center_crop_image),
                }
                paths: dict[str, str] = {}
                hashes: dict[str, str] = {}
                for view, pixels in images.items():
                    image_path = root / f"{key}-{view}.png"
                    imageio.imwrite(image_path, np.asarray(pixels))
                    paths[view] = str(image_path)
                    hashes[view] = hashlib.sha256(image_path.read_bytes()).hexdigest()
                records.append({
                    "family": family,
                    "camera_model": camera_model,
                    "condition": "clean",
                    "seed": 0,
                    "settling_physical_steps": env.steps,
                    "image_paths": paths,
                    "image_sha256": hashes,
                    "image_geometry": "180-degree collection transform, upstream JPEG/Lanczos resize224, upstream90%-area center crop and resize224",
                    "task_spec": dict(env.spec),
                    "camera_calibration_evaluator_only": env._camera_calibration(),
                    "mug_position_evaluator_only_m": env._position("red_coffee_mug_1"),
                    "tray_position_evaluator_only_m": env._position("wooden_tray_1"),
                    "diagnostic_only": True,
                })
            finally:
                env.close()

    report = {
        "kind": "cup_camera_input_framing_diagnostic",
        "diagnostic_only": True,
        "scope": "Six family/camera captures after 30 zero-motion open-gripper settling actions; no policy or effectiveness evaluation.",
        "families": list(FAMILIES),
        "camera_models": list(CAMERA_MODELS),
        "records": records,
    }
    report_path = root / "camera_diagnostics.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
