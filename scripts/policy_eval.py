"""Pinned OpenVLA-OFT evaluation on Modal. Local machine receives reports only."""
import json
import os
from pathlib import Path
import re
import sys

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

app = modal.App("sep-openvla-baseline")
cache = modal.Volume.from_name("sep-model-cache", create_if_missing=True, version=2)
results = modal.Volume.from_name("sep-results", create_if_missing=True, version=2)
lock = (json.loads(Path(os.environ.get("SEP_LOCK_FILE", "configs/sources.lock.json")).read_text())
        if modal.is_local() else None)
download_image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.25.2")


def policy_image(provenance):
    from scripts.sim_smoke import simulator_image
    repos = provenance["repositories"]
    for entry in repos.values():
        if not re.fullmatch(r"[a-f0-9]{40}", entry["commit"]):
            raise ValueError("Upstream commit must be immutable")
    # Rewrite only two moving git dependencies to their audited commits.
    edits = (
        "from pathlib import Path; p=Path('/opt/openvla-oft/pyproject.toml'); "
        "s=p.read_text(); "
        f"s=s.replace('transformers-openvla-oft.git', 'transformers-openvla-oft.git@{repos['transformers']['commit']}'); "
        f"s=s.replace('dlimp_openvla', 'dlimp_openvla@{repos['dlimp']['commit']}'); "
        "p.write_text(s)"
    )
    import shlex
    return (simulator_image(provenance)
            .run_commands(
                "git clone https://github.com/moojink/openvla-oft.git /opt/openvla-oft",
                f"git -C /opt/openvla-oft checkout {repos['openvla_oft']['commit']}",
                "python -c " + shlex.quote(edits),
                "pip install -e /opt/openvla-oft",
            )
            .pip_install("tensorflow-metadata==1.14.0", "accelerate==0.30.1",
                         "huggingface_hub==0.25.2")
            .pip_install("wandb==0.17.9")
            .run_commands("pip check")
            .pip_install("imageio[ffmpeg]==2.34.2")
            .env({"HF_HOME": "/cache/huggingface", "TF_CPP_MIN_LOG_LEVEL": "2",
                  "TOKENIZERS_PARALLELISM": "false", "WANDB_MODE": "disabled"})
            .add_local_python_source("sep"))


@app.function(image=download_image, timeout=1200, retries=0, max_containers=1,
              volumes={"/cache": cache}, memory=2048)
def download_checkpoint(provenance: dict):
    from huggingface_hub import snapshot_download
    model = provenance["model"]
    destination = f"/cache/checkpoints/{model['revision']}"
    snapshot_download(model["id"], revision=model["revision"], local_dir=destination,
                      ignore_patterns=["lora_adapter/*"], max_workers=4)
    cache.commit()
    return {"checkpoint_path": destination, "revision": model["revision"]}


@app.function(image=policy_image(lock) if lock else None, gpu="L40S", timeout=1200,
              retries=0, max_containers=1, memory=32768,
              volumes={"/cache": cache, "/results": results})
def evaluate(provenance: dict, tasks: list[int], resets: list[int],
             mode: str = "baseline", slip: bool = False):
    import datetime
    import uuid
    import yaml
    import subprocess

    sys.path[:0] = ["/opt/LIBERO", "/opt/openvla-oft"]
    os.chdir("/opt/openvla-oft")
    # TensorFlow is needed by upstream image preprocessing, not for GPU work.
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    root = Path("/opt/LIBERO/libero/libero")
    config_dir = Path(os.environ["LIBERO_CONFIG_PATH"])
    config_dir.mkdir(exist_ok=True)
    Path("/tmp/libero-datasets").mkdir(exist_ok=True)
    (config_dir / "config.yaml").write_text(yaml.safe_dump({
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"), "assets": str(root / "assets"),
        "datasets": "/tmp/libero-datasets"}))
    destination = Path("/results") / ("baseline-" + uuid.uuid4().hex[:12])
    destination.mkdir()
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (destination / "requirements.freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    try:
        from sep.rollout import run_policy_rollouts
        checkpoint = f"/cache/checkpoints/{provenance['model']['revision']}"
        report = run_policy_rollouts(checkpoint, str(destination), tasks, resets,
                                     pilot_mode=mode, inject_slip=slip)
        report["artifact_path"] = str(destination)
        report["provenance"] = provenance
        report["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    except Exception:
        import traceback
        (destination / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        results.commit()
        cache.commit()


@app.local_entrypoint()
def main(job: str = "download", tasks: str = "0", resets: str = "0",
         mode: str = "baseline", slip: bool = False):
    Path("artifacts").mkdir(exist_ok=True)
    if job == "download":
        report = download_checkpoint.remote(lock)
    elif job in {"evaluate", "pilot"}:
        task_ids = [int(x) for x in tasks.split(",")]
        reset_ids = [int(x) for x in resets.split(",")]
        if not task_ids or not reset_ids or len(task_ids) * len(reset_ids) > 10:
            raise ValueError("Choose 1..10 episodes total")
        if mode not in {"baseline", "worker_only", "oracle"}:
            raise ValueError("mode must be baseline, worker_only or oracle")
        if mode != "baseline" and task_ids != [0]:
            raise ValueError("The checkpoint pilot currently supports task 0 only")
        if job == "pilot":
            if task_ids != [0] or len(reset_ids) > 3:
                raise ValueError("Pilot matrix supports task 0, at most three resets")
            reports = {}
            for pilot_mode, inject in [("worker_only", False), ("oracle", False),
                                        ("worker_only", True), ("oracle", True)]:
                key = f"{pilot_mode}-{'slip' if inject else 'clean'}"
                condition_report = evaluate.remote(lock, task_ids, reset_ids, pilot_mode, inject)
                reports[key] = condition_report
                (Path("artifacts") / f"pilot-{key}.json").write_text(
                    json.dumps(condition_report, indent=2) + "\n")
            report = {"kind": "oracle_checkpoint_recovery_pilot", "conditions": reports,
                      "interpretation": "Small paired engineering pilot; no learned supervisor or transfer claim"}
        else:
            report = evaluate.remote(lock, task_ids, reset_ids, mode, slip)
    else:
        raise ValueError("job must be download, evaluate or pilot")
    Path("artifacts").mkdir(exist_ok=True)
    (Path("artifacts") / f"policy-{job}.json").write_text(json.dumps(report, indent=2) + "\n")
    if job == "evaluate":
        (Path("artifacts") / f"policy-{mode}-{'slip' if slip else 'clean'}.json").write_text(
            json.dumps(report, indent=2) + "\n")
    if job == "pilot":
        print(json.dumps({key: value["aggregate"] for key, value in report["conditions"].items()}, indent=2))
    else:
        print(json.dumps(report, indent=2))
