"""Render a fixed LIBERO reset on Modal; requires the upstream audit lock first."""
import json
import os
import re
from pathlib import Path

import modal

app = modal.App("shared-embodied-policy-simulator")
volume = modal.Volume.from_name("sep-results", create_if_missing=True, version=2)


def simulator_image(lock):
    commit = lock["repositories"]["libero"]["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected an immutable LIBERO commit from the audit")
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "libegl1", "libgl1", "libgles2", "libglib2.0-0")
        .pip_install("numpy==1.26.4", "torch==2.2.0", "robosuite==1.4.1",
                     "mujoco==2.3.7", "numba==0.59.1", "bddl==1.0.1",
                     "easydict==1.13", "gym==0.25.2", "cloudpickle==2.2.1",
                     "pyyaml==6.0.2", "imageio==2.34.2")
        .run_commands(
            "git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/LIBERO",
            f"git -C /opt/LIBERO checkout {commit}",
            "pip install --no-deps -e /opt/LIBERO",
        )
        .pip_install("future==0.18.3")
        .pip_install("matplotlib==3.8.4")
        .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
              "LIBERO_CONFIG_PATH": "/tmp/libero-config"})
    )


def load_lock():
    path = Path(os.environ.get("SEP_LOCK_FILE", "configs/sources.lock.json"))
    if not path.is_file():
        raise RuntimeError("Run scripts/cloud_preflight.py --job audit first to resolve source revisions")
    return json.loads(path.read_text())


# Image selection is a function-definition option, not a with_options override.
# Only the host reads the local provenance file; it is passed to the container.
source_lock = load_lock() if modal.is_local() else None
image = simulator_image(source_lock) if source_lock is not None else None


@app.function(image=image, gpu="T4", timeout=180, retries=0, max_containers=1,
              volumes={"/results": volume})
def render_reset(provenance: dict):
    import hashlib
    import os
    import platform
    import uuid
    import sys
    import subprocess
    import numpy as np
    import yaml
    import imageio.v3 as imageio
    from importlib.metadata import version

    # LIBERO otherwise prompts interactively at first import.
    root = Path("/opt/LIBERO/libero/libero")
    config = {"benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
              "init_states": str(root / "init_files"), "assets": str(root / "assets"),
              "datasets": "/tmp/libero-datasets"}
    Path(config["datasets"]).mkdir(exist_ok=True)
    config_dir = Path(os.environ["LIBERO_CONFIG_PATH"])
    config_dir.mkdir(exist_ok=True)
    (config_dir / "config.yaml").write_text(yaml.safe_dump(config))
    # Upstream's editable package metadata does not expose its nested namespace
    # consistently with current setuptools; mirror execution from the repo root.
    sys.path.insert(0, "/opt/LIBERO")
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = suite.get_task(0)
    initial_state = np.asarray(suite.get_task_init_states(0)[0], dtype=np.float64)
    destination = Path("/results") / ("sim-smoke-" + uuid.uuid4().hex[:12])
    destination.mkdir()
    (destination / "requirements.freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(root / "bddl_files" / task.problem_folder / task.bddl_file),
        camera_heights=128, camera_widths=128,
    )
    try:
        # Check repeatability in the same container; serialize the actual reset.
        env.seed(7)
        env.reset()
        observation = env.set_init_state(initial_state)
        first = observation["agentview_image"].copy()
        env.seed(7)
        env.reset()
        repeated = env.set_init_state(initial_state)["agentview_image"]
        if not np.array_equal(first, repeated):
            raise RuntimeError("Fixed reset rendered different images on repeat")
        assert first.shape == (128, 128, 3)
        assert np.isfinite(first).all()
        assert first.std() > 1, "Rendered image appears blank"
        np.save(destination / "initial-state.npy", initial_state)
        # Match the orientation correction used by OFT evaluation.
        imageio.imwrite(destination / "reset.png", first[::-1, ::-1])
        for _ in range(10):
            env.step([0, 0, 0, 0, 0, 0, -1])
        report = {"kind": "simulator_smoke_only", "policy_loaded": False,
                  "task": task.language, "seed": 7, "task_index": 0, "reset_index": 0,
                  "repeat_render_equal": True, "image_shape": list(first.shape),
                  "raw_image_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
                  "python": platform.python_version(),
                  "packages": {name: version(name) for name in ["numpy", "torch", "robosuite", "mujoco"]},
                  "upstream": provenance, "artifact_path": str(destination)}
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        env.close()
        volume.commit()
    return report


@app.local_entrypoint()
def main():
    report = render_reset.remote(source_lock)
    Path("artifacts/sim-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
