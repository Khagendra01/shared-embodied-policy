"""Bounded Modal collection/training jobs for the custom research task."""
import json
import os
from pathlib import Path
import sys

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
app = modal.App("sep-shared-research")
cache = modal.Volume.from_name("sep-model-cache", create_if_missing=True, version=2)
data = modal.Volume.from_name("sep-data", create_if_missing=True)
results = modal.Volume.from_name("sep-results", create_if_missing=True, version=2)
source_lock = json.loads(Path("configs/sources.lock.json").read_text()) if modal.is_local() else None


def research_image(lock):
    from scripts.policy_eval import policy_image
    return policy_image(lock)


def prepare_runtime():
    import yaml
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    sys.path[:0] = ["/opt/LIBERO", "/opt/openvla-oft"]
    os.chdir("/opt/openvla-oft")
    root = Path("/opt/LIBERO/libero/libero")
    config_dir = Path(os.environ["LIBERO_CONFIG_PATH"])
    config_dir.mkdir(exist_ok=True)
    Path("/tmp/libero-datasets").mkdir(exist_ok=True)
    (config_dir / "config.yaml").write_text(yaml.safe_dump({
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"), "assets": str(root / "assets"),
        "datasets": "/tmp/libero-datasets"}))


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu=["L40S", "A10"], timeout=1800, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/data": data, "/results": results})
def worker_matrix(training_dir: str, records: str, cases: str, reset_seed: int, provenance: dict,
                  history_steps: int = 0):
    import uuid
    import torch
    prepare_runtime()
    results.reload()
    data.reload()
    selected = [tuple(case.split(":")) for case in cases.split(",")]
    if (not 1 <= len(selected) <= 6 or len(set(selected)) != len(selected) or any(
            len(case) != 2 or case[0] not in {"train", "dev", "test"} or
            case[1] not in {"pan_both_v1", "orbit_external_v2"} for case in selected)):
        raise ValueError("Expected up to six unique family:camera_model cases")
    if not training_dir.startswith("/results/") or ".." in Path(training_dir).parts:
        raise ValueError("Expected cloud training artifact")
    from sep.shared_training import load_shared
    from sep.cup_worker import evaluate_cup_worker
    from sep.source_snapshot import snapshot_sources
    destination = Path("/results") / ("cup-worker-matrix-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud worker matrix directory: {destination}", flush=True)
    checkpoint = f"/cache/checkpoints/{provenance['model']['revision']}"
    runtime = load_shared(checkpoint, lora_path=str(Path(training_dir) / "shared_adapter"),
                          num_images=4 if history_steps else 2)
    report = {"kind": "worker_generalization_development_matrix", "training_dir": training_dir,
              "artifact_path": str(destination), "gpu_name": torch.cuda.get_device_name(runtime.device),
              "cases": [], "limits": "Development conditions, not final generalization or supervisor efficacy"}
    scored_splits = set()
    try:
        for family, camera_model in selected:
            result = evaluate_cup_worker(checkpoint, str(destination / f"{family}-{camera_model}"),
                training_dir=training_dir, family=family, camera_model=camera_model, seeds=(reset_seed,),
                records_path=records if family not in scored_splits else "", runtime=runtime,
                history_steps=history_steps)
            scored_splits.add(family)
            report["cases"].append(result)
            (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            results.commit()
        return report
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              timeout=180, retries=0, max_containers=1,
              volumes={"/cache": cache, "/data": data, "/results": results})
def training_runtime_fixture(provenance: dict):
    """Reuse real baseline images/actions to debug training, not test transfer."""
    import shutil
    import numpy as np
    prepare_runtime()
    from sep.demonstrations import normalize_controller_action, retained_language_examples
    from experiments.robot.libero.libero_utils import quat2axisangle
    from experiments.robot.openvla_utils import resize_image_for_policy
    import imageio.v3 as imageio

    source = Path("/results/baseline-feed7bb9cf0b/episodes")
    destination = Path("/data/runtime-debug-baseline")
    destination.mkdir(exist_ok=True)
    checkpoint = Path(f"/cache/checkpoints/{provenance['model']['revision']}")
    key = "libero_spatial_no_noops"
    stats = json.loads((checkpoint / "dataset_statistics.json").read_text())[key]["action"]
    records = []
    for task, split in enumerate(["train", "dev", "test"]):
        episode = f"task_{task:02d}_reset_00"
        folder = source / episode
        rows = [json.loads(line) for line in (folder / "actions.jsonl").open()]
        actions = [row["executed_action"] for row in rows if row["type"] == "executed_action"][:8]
        state = next(json.loads(line)["lowdim"] for line in (folder / "eval-state.jsonl").open()
                     if json.loads(line)["type"] == "observation_state")
        prop = np.concatenate([state["robot0_eef_pos"], quat2axisangle(np.asarray(state["robot0_eef_quat"])),
                               state["robot0_gripper_qpos"]]).tolist()
        image_path = destination / f"{episode}.png"
        # Saved first.png is already correctly oriented; no wrist image was
        # saved, so this explicitly tests single-image plumbing only.
        imageio.imwrite(image_path, resize_image_for_policy(imageio.imread(folder / "first.png"), 224))
        common = {"episode_id": episode, "family_id": f"task-{task}", "split": split,
                  "timestep": 0, "proprio": prop, "image_path": str(image_path),
                  "instruction": "Pick up the black bowl and place it on the plate."}
        records.append({**common, "role": "worker", "action_source": "expert",
                        "normalized_actions": [normalize_controller_action(a, stats) for a in actions],
                        "normalization_key": key, "action_units": "normalized_dataset"})
        records.append({**common, "role": "supervisor", "decision": "WAIT", "event_type": "progress"})
    records.extend(retained_language_examples())
    path = destination / "records.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    data.commit()
    return {"records_path": str(path), "kind": "runtime_debug_only_real_baseline_replay",
            "limitations": "One sample per role and split; single image; never evidence of learning or transfer"}


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="T4", timeout=1800, retries=0, max_containers=1,
              memory=16384, volumes={"/cache": cache, "/data": data, "/results": results})
def collect(seeds: int, provenance: dict, camera_model: str = "pan_both_v1", history_steps: int = 0):
    import uuid
    prepare_runtime()
    from sep.collection import collect_cup_dataset
    from sep.source_snapshot import snapshot_sources
    destination = "/data/cup-" + uuid.uuid4().hex[:12]
    print(f"Cloud collection artifact directory: {destination}", flush=True)
    snapshot_sources(Path(destination) / "source", __file__)
    try:
        report = collect_cup_dataset(f"/cache/checkpoints/{provenance['model']['revision']}",
                                     destination, seeds_per_split=seeds, camera_model=camera_model,
                                     history_steps=history_steps)
        report["source_lock"] = provenance
        Path(destination, "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        data.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="A100-40GB", timeout=1800, retries=0, max_containers=1,
              memory=49152, volumes={"/cache": cache, "/data": data, "/results": results})
def train(records_path: str, steps: int, seed: int, provenance: dict,
          role_weights: dict | None = None, initial_training_dir: str = "",
          learning_rate: float = 1e-4, checkpoint_every: int = 25,
          resume_checkpoint: str = ""):
    import hashlib
    import subprocess
    import traceback
    import uuid

    if not 1 <= steps <= 500:
        raise ValueError("A single training job is bounded to 1..500 optimizer steps")
    prepare_runtime()
    data.reload()
    if resume_checkpoint:
        results.reload()
        if (not resume_checkpoint.startswith('/results/') or '..' in Path(resume_checkpoint).parts or
                not Path(resume_checkpoint).is_dir()):
            raise ValueError('Expected a saved cloud resume checkpoint')
    if initial_training_dir:
        results.reload()
        initial = Path(initial_training_dir)
        if not str(initial).startswith("/results/") or ".." in initial.parts or not (initial / "shared_adapter").is_dir():
            raise ValueError("Expected an existing cloud training artifact for the initial weights")
    path = Path(records_path)
    if not str(path).startswith("/data/") or ".." in path.parts or not path.is_file():
        raise ValueError("Records must be an existing JSONL file in the data Volume")
    manifest_path = path.parent / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("kind") == "custom_cup_expert_collection" and not manifest.get("train_eligible"):
            raise ValueError("Cup collection did not pass all physical oracle/recovery gates")
        if manifest.get("kind") == "custom_cup_expert_collection" and not manifest.get("warmup_excluded_from_imitation"):
            raise ValueError("Cup imitation must exclude reset-settling actions already performed by the executor")
        replay = manifest.get("on_policy_supervisor_replay")
        if replay and not replay.get("ready_for_training"):
            raise ValueError("On-policy replay did not pass its initial-state and terminal agreement checks")
    destination = Path("/results") / ("shared-train-" + uuid.uuid4().hex[:12])
    print(f"Cloud training artifact directory: {destination}", flush=True)
    destination.mkdir()
    from sep.source_snapshot import snapshot_sources
    snapshot_sources(destination / "source", __file__)
    metadata = {"records_path": str(path), "records_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "steps": steps, "seed": seed, "role_weights": role_weights,
                "learning_rate": learning_rate,
                "initial_training_dir": initial_training_dir or None,
                "resume_checkpoint": resume_checkpoint or None,
                "checkpoint_every": checkpoint_every,
                "source_lock": provenance}
    (destination / "provenance.json").write_text(json.dumps(metadata, indent=2))
    (destination / "requirements.freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    try:
        from sep.shared_training import train_shared
        checkpoint = f"/cache/checkpoints/{provenance['model']['revision']}"
        report = train_shared(checkpoint, str(path), str(destination), steps=steps, seed=seed,
                               role_weights=role_weights, initial_training_dir=initial_training_dir or None,
                               learning_rate=learning_rate, checkpoint_every=checkpoint_every,
                               resume_checkpoint=resume_checkpoint or None, checkpoint_commit=results.commit)
        report["artifact_path"] = str(destination)
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return json.loads(json.dumps(report))
    except Exception:
        (destination / "error.txt").write_text(traceback.format_exc())
        print(f"Failed training diagnostics: {destination}", flush=True)
        raise
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="L40S", timeout=900, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/data": data, "/results": results})
def audit_training(training_dir: str, records_path: str, provenance: dict):
    prepare_runtime()
    data.reload()
    results.reload()
    if not training_dir.startswith("/results/") or ".." in Path(training_dir).parts:
        raise ValueError("Expected a training directory in results Volume")
    from sep.training_audit import audit_training_run
    report = audit_training_run(f"/cache/checkpoints/{provenance['model']['revision']}",
                                training_dir, records_path)
    Path(training_dir, "reload-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    results.commit()
    return json.loads(json.dumps(report))


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu=["L40S", "A10"], timeout=1800, retries=0, max_containers=1,
              memory=49152, volumes={"/cache": cache, "/data": data, "/results": results})
def transfer(records_path: str, arm: str, steps: int, seed: int, provenance: dict):
    import uuid
    import traceback
    prepare_runtime()
    data.reload()
    path = Path(records_path)
    if not str(path).startswith("/data/") or ".." in path.parts or not path.is_file():
        raise ValueError("Expected rendered records in the data Volume")
    destination = Path("/results") / ("transfer-" + uuid.uuid4().hex[:12])
    print(f"Cloud transfer artifact directory: {destination}", flush=True)
    destination.mkdir()
    from sep.source_snapshot import snapshot_sources
    snapshot_sources(destination / "source", __file__)
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2))
    try:
        from sep.transfer_training import train_transfer
        return train_transfer(f"/cache/checkpoints/{provenance['model']['revision']}",
                              str(path), str(destination), arm=arm, steps=steps, seed=seed)
    except Exception:
        (destination / "error.txt").write_text(traceback.format_exc())
        print(f"Transfer diagnostics: {destination}", flush=True)
        raise
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu=["L40S", "A10"], timeout=900, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/data": data, "/results": results})
def evaluate_worker(training_dir: str, family: str, provenance: dict, records: str = "", reset_seed: int = 0,
                    camera_model: str = "pan_both_v1", history_steps: int = 0):
    import uuid
    prepare_runtime()
    results.reload()
    data.reload()
    if training_dir and (not training_dir.startswith("/results/") or ".." in Path(training_dir).parts):
        raise ValueError("Expected a cloud training directory")
    from sep.cup_worker import evaluate_cup_worker
    destination = "/results/cup-worker-" + uuid.uuid4().hex[:12]
    print(f"Cloud worker evaluation artifact directory: {destination}", flush=True)
    from sep.source_snapshot import snapshot_sources
    snapshot_sources(Path(destination) / "source", __file__)
    try:
        return evaluate_cup_worker(f"/cache/checkpoints/{provenance['model']['revision']}", destination,
                                   training_dir=training_dir, family=family, records_path=records, seeds=(reset_seed,),
                                   camera_model=camera_model, history_steps=history_steps)
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="A10", timeout=1800, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/data": data, "/results": results})
def checkpoint_pilot(training_dir: str, family: str, modes: str, conditions: str, provenance: dict,
                     reset_seed: int = 0, camera_model: str = "pan_both_v1", history_steps: int = 0,
                     revision_goal_mode: str = "original_task"):
    import uuid
    prepare_runtime()
    results.reload()
    modes = modes.split(",")
    conditions = conditions.split(",")
    if (not modes or not conditions or len(modes) * len(conditions) > 15 or
            len(set(modes)) != len(modes) or len(set(conditions)) != len(conditions) or
            not set(modes) <= {"worker_only", "learned_checkpoint", "oracle_checkpoint", "scripted_visual", "single_context"} or
            not set(conditions) <= {"clean", "recoverable_slip", "ambiguous"}):
        raise ValueError("Expected a bounded checkpoint pilot matrix")
    if not training_dir.startswith("/results/") or ".." in Path(training_dir).parts:
        raise ValueError("Expected an existing trained checkpoint")
    from sep.shared_training import load_shared
    from sep.cup_checkpoint_evaluation import evaluate_checkpoint_pilot
    from sep.source_snapshot import snapshot_sources
    import torch
    destination = Path("/results") / ("cup-checkpoints-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud checkpoint pilot directory: {destination}", flush=True)
    checkpoint = f"/cache/checkpoints/{provenance['model']['revision']}"
    runtime = load_shared(checkpoint, lora_path=str(Path(training_dir) / "shared_adapter"),
                          num_images=4 if history_steps else 2)
    report = {"kind": "custom_cup_checkpoint_development_matrix", "training_dir": training_dir,
              "camera_model": camera_model, "actor_history_steps": history_steps,
              "revision_goal_mode": revision_goal_mode,
              "artifact_path": str(destination), "gpu_name": torch.cuda.get_device_name(runtime.device),
              "episodes": [], "source_lock": provenance,
              "limits": "Checkpoint deployment pilot; no private-memory architecture or weight-sharing efficacy claim"}
    try:
        for condition in conditions:
            for mode in modes:
                episode = evaluate_checkpoint_pilot(checkpoint, training_dir, str(destination),
                    mode=mode, condition=condition, family=family, seed=reset_seed, runtime=runtime,
                    camera_model=camera_model, history_steps=history_steps,
                    revision_goal_mode=revision_goal_mode)
                report["episodes"].append(episode)
                (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                results.commit()
                print(f"{mode} {condition}: success={episode['success']} reason={episode['stop_reason']}", flush=True)
        return report
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="T4", timeout=600, retries=0, max_containers=1,
              memory=16384, volumes={"/data": data, "/results": results})
def replay_supervision(pilot_dir: str, records_path: str, provenance: dict):
    import uuid
    prepare_runtime()
    results.reload()
    data.reload()
    if (not pilot_dir.startswith("/results/") or ".." in Path(pilot_dir).parts or
            not records_path.startswith("/data/") or ".." in Path(records_path).parts):
        raise ValueError("Expected cloud pilot artifacts and base data paths")
    audit = json.loads(Path(pilot_dir, "artifact-audit.json").read_text())
    if not audit.get("passed"):
        raise ValueError("Pilot artifact audit must pass before replay extraction")
    from sep.checkpoint_replay import replay_supervisor_examples
    from sep.source_snapshot import snapshot_sources
    destination = Path("/data") / ("cup-replay-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud supervisor replay directory: {destination}", flush=True)
    try:
        report = replay_supervisor_examples(pilot_dir, records_path, str(destination))
        report["source_lock"] = provenance
        (destination / "replay-report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        data.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="T4", timeout=600, retries=0, max_containers=1,
              memory=16384, volumes={"/data": data, "/results": results})
def correction_pilot(pilot_dir: str, grasp_tolerance: float = .055, orientation_reference: str = "reset",
                     accept_held_after_timeout: bool = False, object_feedback_transport: bool = False,
                     diagnostics_only: bool = False, position_only_motion: bool = False):
    import uuid
    prepare_runtime()
    results.reload()
    if not pilot_dir.startswith("/results/") or ".." in Path(pilot_dir).parts:
        raise ValueError("Expected source pilot in results Volume")
    from sep.correction_pilot import qualify_correction
    from sep.source_snapshot import snapshot_sources
    destination = Path("/results") / ("cup-correction-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud teacher correction qualification directory: {destination}", flush=True)
    try:
        return qualify_correction(pilot_dir, str(destination), grasp_tolerance=grasp_tolerance, orientation_reference=orientation_reference, accept_held_after_timeout=accept_held_after_timeout, object_feedback_transport=object_feedback_transport,
                                  diagnostics_only=diagnostics_only, position_only_motion=position_only_motion)
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu=["A10", "L40S"], timeout=900, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/results": results})
def policy_correction_pilot(pilot_dir: str, training_dir: str, provenance: dict):
    import uuid
    prepare_runtime()
    cache.reload()
    results.reload()
    for value in (pilot_dir, training_dir):
        if not value.startswith("/results/") or ".." in Path(value).parts:
            raise ValueError("Expected existing cloud pilot and teacher checkpoint")
    from sep.shared_training import load_shared
    from sep.cup_policy_correction import continue_policy
    from sep.correction_pilot import qualify_correction
    from sep.source_snapshot import snapshot_sources
    destination = Path("/results") / ("cup-policy-correction-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud policy teacher qualification directory: {destination}", flush=True)
    try:
        def continuation(env, max_steps):
            # Initialize the teacher only after the strict replay gate; model loading
            # must not influence the simulator's reset RNG or initialization.
            runtime = load_shared(f"/cache/checkpoints/{provenance['model']['revision']}",
                                 lora_path=str(Path(training_dir) / "shared_adapter"), num_images=2)
            return continue_policy(env, runtime, max_steps)
        return qualify_correction(pilot_dir, str(destination),
            continuation=continuation,
            teacher_identity={"training_dir": training_dir, "source_lock": provenance,
                              "num_images": 2, "history_steps": 0})
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="T4", timeout=600, retries=0, max_containers=1,
              memory=16384, volumes={"/results": results})
def physics_diagnostic(qualification_dir: str):
    import uuid
    prepare_runtime()
    results.reload()
    if not qualification_dir.startswith("/results/") or ".." in Path(qualification_dir).parts:
        raise ValueError("Expected cloud correction qualification directory")
    from sep.physics_diagnostic import inspect_endpoint
    from sep.source_snapshot import snapshot_sources
    destination = Path("/results") / ("cup-physics-diagnostic-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud correction physics diagnostic directory: {destination}", flush=True)
    try:
        report = inspect_endpoint(qualification_dir, str(destination))
        report["artifact_path"] = str(destination)
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="T4", timeout=900, retries=0, max_containers=1,
              memory=16384, volumes={"/data": data, "/results": results})
def correction_records(qualification_dir: str, records_path: str, seed: int):
    import uuid
    prepare_runtime()
    results.reload()
    data.reload()
    if (not qualification_dir.startswith("/results/") or ".." in Path(qualification_dir).parts or
            not records_path.startswith("/data/") or ".." in Path(records_path).parts):
        raise ValueError("Expected qualification in results and parent records in data Volume")
    from sep.correction_records import build_correction_records
    from sep.source_snapshot import snapshot_sources
    destination = Path("/data") / ("cup-correction-records-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud correction datasets directory: {destination}", flush=True)
    try:
        report = build_correction_records(qualification_dir, records_path, str(destination), seed)
        (destination / "record-report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        data.commit()


@app.function(image=modal.Image.debian_slim(python_version="3.11").add_local_python_source("sep"),
              timeout=300, retries=0, volumes={"/data": data})
def revision_goal_records(correction_path: str, demonstration_path: str, goal_mode: str):
    import uuid
    data.reload()
    for path in (correction_path, demonstration_path):
        if not path.startswith("/data/") or ".." in Path(path).parts:
            raise ValueError("Expected paired parent records in data Volume")
    from sep.revision_goal_records import build_revision_goal_records
    from sep.source_snapshot import snapshot_sources
    destination = Path("/data") / ("cup-revision-goal-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud revision-goal datasets directory: {destination}", flush=True)
    try:
        report = build_revision_goal_records(correction_path, demonstration_path, str(destination), goal_mode)
        (destination / "record-report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        data.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="A10", timeout=1800, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/results": results})
def goal_message_pilot(training_dir: str, provenance: dict, include_worker_baseline: bool = False):
    import uuid
    import torch
    prepare_runtime()
    results.reload()
    if not training_dir.startswith("/results/") or ".." in Path(training_dir).parts:
        raise ValueError("Expected a saved worker checkpoint")
    from sep.shared_training import load_shared
    from sep.cup_checkpoint_evaluation import evaluate_checkpoint_pilot
    from sep.supervisor_probe import _component_hashes
    from sep.source_snapshot import snapshot_sources
    destination = Path("/results") / ("cup-goal-message-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud paired goal-message pilot directory: {destination}", flush=True)
    before = _component_hashes(Path(training_dir))
    checkpoint = f"/cache/checkpoints/{provenance['model']['revision']}"
    runtime = load_shared(checkpoint, lora_path=str(Path(training_dir) / "shared_adapter"), num_images=4)
    reports = {}
    try:
        variants = [("original_task", "original_task", "oracle_checkpoint"),
                    ("regrasp_then_finish_v1", "regrasp_then_finish_v1", "oracle_checkpoint")]
        if include_worker_baseline:
            variants.append(("worker_only", "original_task", "worker_only"))
        for variant_name, goal_mode, actor_mode in variants:
            child = destination / variant_name
            child.mkdir()
            report = {"kind": "custom_cup_checkpoint_development_matrix", "training_dir": training_dir,
                      "camera_model": "orbit_external_v2", "actor_history_steps": 8,
                      "revision_goal_mode": goal_mode, "artifact_path": str(child),
                      "gpu_name": torch.cuda.get_device_name(runtime.device),
                      "episodes": [], "source_lock": provenance}
            for condition in ("clean", "recoverable_slip", "ambiguous"):
                episode = evaluate_checkpoint_pilot(checkpoint, training_dir, str(child),
                    mode=actor_mode, condition=condition, family="train", seed=0,
                    runtime=runtime, camera_model="orbit_external_v2", history_steps=8,
                    revision_goal_mode=goal_mode)
                report["episodes"].append(episode)
                (child / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                results.commit()
                print(f"{variant_name}/{condition}: success={episode['success']}", flush=True)
            reports[variant_name] = str(child)
        after = _component_hashes(Path(training_dir))
        summary = {"kind": "same_worker_goal_message_development_pilot", "training_dir": training_dir,
                   "artifact_path": str(destination), "goal_variant_paths": reports,
                   "gpu_name": torch.cuda.get_device_name(runtime.device),
                   "same_runtime_across_goal_variants": True, "gpu_request": "A10",
                   "includes_worker_baseline": include_worker_baseline,
                   "checkpoint_files_unchanged": before == after, "component_hashes": after,
                   "limits": "One training reset; same weights and GPU; requires trace audits and paired reset checks before interpretation."}
        (destination / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="T4", timeout=300, retries=0, max_containers=1,
              memory=16384, volumes={"/results": results})
def camera_diagnostic():
    import uuid
    prepare_runtime()
    from sep.camera_diagnostics import capture_camera_inputs
    from sep.source_snapshot import snapshot_sources
    destination = Path("/results") / ("camera-framing-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud camera diagnostic directory: {destination}", flush=True)
    try:
        return capture_camera_inputs(str(destination))
    finally:
        results.commit()


@app.function(image=modal.Image.debian_slim(python_version="3.11").add_local_python_source("sep"),
              timeout=300, retries=0, max_containers=1, volumes={"/data": data})
def audit_data(records_path: str, previous_records: str = ""):
    data.reload()
    if not records_path.startswith("/data/") or ".." in Path(records_path).parts:
        raise ValueError("Expected records in data Volume")
    from sep.collection_audit import audit_collection
    report = audit_collection(records_path)
    if previous_records:
        if not previous_records.startswith("/data/") or ".." in Path(previous_records).parts:
            raise ValueError("Expected previous records in data Volume")
        from sep.collection_audit import compare_start_examples
        report["reset_alias_comparison"] = compare_start_examples(previous_records, records_path)
    audit_path = Path(records_path).parent / "collection-audit.json"
    audit_path.write_text(json.dumps(report, indent=2) + "\n")
    data.commit()
    return report


@app.function(image=modal.Image.debian_slim(python_version="3.11").add_local_python_source("sep"),
              timeout=180, retries=0, max_containers=1, volumes={"/results": results})
def audit_checkpoints(pilot_dir: str, modes: str = "worker_only,learned_checkpoint,oracle_checkpoint"):
    results.reload()
    path = Path(pilot_dir)
    if not str(path).startswith("/results/") or ".." in path.parts:
        raise ValueError("Expected pilot artifacts in results Volume")
    from sep.checkpoint_audit import audit_checkpoint_matrix
    from sep.source_snapshot import snapshot_sources
    snapshot_sources(path / "audit-source", __file__)
    report = audit_checkpoint_matrix(path / "report.json", expected_modes=set(modes.split(',')))
    (path / "artifact-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    results.commit()
    return report


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu=["L40S", "A10"], timeout=900, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/data": data, "/results": results})
def supervisor_probe(training_dir: str, records_path: str, seed: int, provenance: dict,
                     decoder_mode: str = "separate"):
    import uuid
    prepare_runtime()
    results.reload()
    data.reload()
    if (not training_dir.startswith("/results/") or ".." in Path(training_dir).parts or
            not records_path.startswith("/data/") or ".." in Path(records_path).parts):
        raise ValueError("Expected cloud checkpoint and records paths")
    from sep.supervisor_probe import fit_supervisor_probe
    from sep.source_snapshot import snapshot_sources
    destination = Path("/results") / ("supervisor-probe-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud frozen supervisor probe directory: {destination}", flush=True)
    try:
        report = fit_supervisor_probe(f"/cache/checkpoints/{provenance['model']['revision']}",
            training_dir, records_path, str(destination), seed=seed, decoder_mode=decoder_mode)
        report["artifact_path"] = str(destination)
        report["source_lock"] = provenance
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              timeout=600, retries=0, max_containers=1, memory=4096,
              volumes={"/data": data, "/results": results})
def inverse_baseline(records_path: str):
    import uuid
    data.reload()
    results.reload()
    if not records_path.startswith("/data/") or ".." in Path(records_path).parts:
        raise ValueError("Expected cloud records path")
    from sep.calibrated_inverse_baseline import run_calibrated_inverse_baseline
    from sep.source_snapshot import snapshot_sources
    destination = Path("/results") / ("calibrated-inverse-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    print(f"Cloud calibrated inverse baseline directory: {destination}", flush=True)
    try:
        report = run_calibrated_inverse_baseline(records_path, str(destination))
        report["artifact_path"] = str(destination)
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              timeout=180, retries=0, max_containers=1, volumes={"/results": results})
def compare_checkpoints(pilot_dirs: str):
    import uuid
    from sep.checkpoint_audit import audit_checkpoint_matrix
    from sep.source_snapshot import snapshot_sources
    results.reload()
    paths = [Path(p) for p in pilot_dirs.split(",")]
    if not 2 <= len(paths) <= 4 or any(not str(p).startswith("/results/") or ".." in p.parts for p in paths):
        raise ValueError("Expected two to four existing cloud pilot directories")
    inputs = [json.loads((p / "report.json").read_text()) for p in paths]
    if any(any(item.get(key) != inputs[0].get(key) for key in
               ("camera_model", "source_lock")) or
               item.get("actor_history_steps", 0) != inputs[0].get("actor_history_steps", 0)
               for item in inputs[1:]):
        raise ValueError("Comparison requires matching cameras, history, and pinned sources")
    from sep.supervisor_probe import _component_hashes, _sha256
    core_hashes = [_component_hashes(Path(item["training_dir"])) for item in inputs]
    if any(hashes != core_hashes[0] for hashes in core_hashes[1:]):
        raise ValueError("Comparison requires byte-identical worker/core components")
    decoder_hashes = {}
    for item in inputs:
        for mode, filename in (("learned_checkpoint", "supervisor_probe.pt"), ("single_context", "unified_probe.pt")):
            if any(e["mode"] == mode for e in item["episodes"]):
                digest = _sha256(Path(item["training_dir"]) / filename)
                if mode in decoder_hashes and decoder_hashes[mode] != digest:
                    raise ValueError("Comparison mixes different decision heads for one mode")
                decoder_hashes[mode] = digest
    episodes = [e for item in inputs for e in item["episodes"]]
    if len({(e["family"], e["seed"]) for e in episodes}) != 1:
        raise ValueError("Comparison requires one paired reset and layout")
    modes = {"worker_only", "learned_checkpoint", "oracle_checkpoint", "scripted_visual"}
    if any(e["mode"] == "single_context" for e in episodes):
        modes.add("single_context")
    memory_equipped = all(e.get("actor_history_steps", 0) == 8 for e in episodes)
    destination = Path("/results") / ("checkpoint-comparison-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    kind = ("five_arm_bounded_history_development_pilot" if memory_equipped else
            "five_mode_current_observation_runtime_debug") if len(modes) == 5 else "four_arm_checkpoint_development_comparison"
    report = {"kind": kind, "artifact_path": str(destination),
        "training_dir": inputs[0]["training_dir"], "camera_model": inputs[0]["camera_model"],
        "derived_from": [str(p) for p in paths], "source_lock": inputs[0]["source_lock"],
        "episodes": episodes, "worker_core_sha256": core_hashes[0], "decision_head_sha256": decoder_hashes,
        "memory_equipped": memory_equipped,
        "limits": "One development reset; no final architecture or weight-sharing efficacy claim; current-observation-only runs do not qualify the memory-equipped comparison"}
    path = destination / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        report["artifact_audit"] = audit_checkpoint_matrix(path, expected_modes=modes)
        report["summary_by_mode"] = {mode: {"successes": sum(e["success"] for e in episodes if e["mode"] == mode),
            "episodes": sum(e["mode"] == mode for e in episodes),
            "physical_steps": {e["condition"]: e["physical_steps"] for e in episodes if e["mode"] == mode},
            "model_call_wall_seconds": {e["condition"]: sum(e.get("query_seconds", [])) for e in episodes if e["mode"] == mode},
            "cpu_visual_verifier_seconds": sum(sum(e.get("scripted_verifier_seconds", [])) for e in episodes if e["mode"] == mode)}
            for mode in sorted(modes)}
        path.write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              timeout=180, retries=0, max_containers=1,
              memory=4096, volumes={"/data": data})
def prepare_frame_calibration(records_path: str):
    import uuid
    from sep.frame_calibration import prepare_camera_calibrated_records
    from sep.source_snapshot import snapshot_sources
    data.reload()
    if not records_path.startswith("/data/") or ".." in Path(records_path).parts:
        raise ValueError("Expected cloud source records")
    destination = Path("/data") / ("rendered-frames-calibrated-" + uuid.uuid4().hex[:12])
    snapshot_sources(destination / "source", __file__)
    try:
        return prepare_camera_calibrated_records(records_path, destination)
    finally:
        data.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu=["L40S", "A10"], timeout=900, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/data": data, "/results": results})
def semantic_attention(records_path: str, training_dir: str, provenance: dict):
    import uuid
    prepare_runtime()
    results.reload()
    data.reload()
    if (not records_path.startswith('/data/') or '..' in Path(records_path).parts or
            not training_dir.startswith('/results/') or '..' in Path(training_dir).parts):
        raise ValueError('Expected cloud data and transfer checkpoint paths')
    from sep.semantic_diagnostic import run_semantic_diagnostic
    from sep.source_snapshot import snapshot_sources
    destination = Path('/results') / ('semantic-attention-' + uuid.uuid4().hex[:12])
    snapshot_sources(destination / 'source', __file__)
    print(f'Cloud semantic diagnostic directory: {destination}', flush=True)
    try:
        report = run_semantic_diagnostic(f"/cache/checkpoints/{provenance['model']['revision']}",
            records_path, training_dir, str(destination))
        report['artifact_path'] = str(destination)
        (destination / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        return report
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="A10", timeout=900, retries=0, max_containers=1,
              memory=32768, volumes={"/cache": cache, "/data": data, "/results": results})
def worker_fit(training_dir: str, records_path: str, provenance: dict):
    import uuid
    prepare_runtime()
    results.reload()
    data.reload()
    if (not training_dir.startswith('/results/') or '..' in Path(training_dir).parts or
            not records_path.startswith('/data/') or '..' in Path(records_path).parts):
        raise ValueError('Expected cloud checkpoint and records paths')
    from sep.shared_training import load_shared
    from sep.supervisor_probe import _component_hashes
    from sep.source_snapshot import snapshot_sources
    from sep.worker_fit_audit import audit_worker_fit
    destination = Path('/results') / ('worker-fit-' + uuid.uuid4().hex[:12])
    snapshot_sources(destination / 'source', __file__)
    print(f'Cloud worker fit directory: {destination}', flush=True)
    before = _component_hashes(Path(training_dir))
    try:
        runtime = load_shared(f"/cache/checkpoints/{provenance['model']['revision']}",
                              lora_path=str(Path(training_dir) / 'shared_adapter'), num_images=4)
        report = audit_worker_fit(runtime, records_path, destination)
        report['training_dir'] = training_dir
        report['checkpoint_files_unchanged'] = before == _component_hashes(Path(training_dir))
        report['source_lock'] = provenance
        (destination / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        return report
    finally:
        results.commit()


@app.function(image=research_image(source_lock) if source_lock else None,
              gpu="A10", timeout=180, retries=0,
              volumes={"/results": results})
def resume_smoke():
    import random
    import uuid
    import numpy as np
    import torch
    from sep.training_resume import save_checkpoint, load_checkpoint, capture_rng_state, restore_rng_state
    from sep.source_snapshot import snapshot_sources
    destination = Path('/results') / ('resume-smoke-' + uuid.uuid4().hex[:12])
    snapshot_sources(destination / 'source', __file__)
    class Tiny(torch.nn.Linear):
        def save_pretrained(self, path):
            Path(path).mkdir(parents=True)
            torch.save(self.state_dict(), Path(path) / 'adapter.pt')
    def make():
        modules = [Tiny(2, 2).cuda(), torch.nn.Linear(2, 2).cuda(), torch.nn.Linear(2, 2).cuda()]
        params = [p for module in modules for p in module.parameters()]
        return modules, torch.optim.AdamW(params, lr=.01)
    def update(modules, optimizer, rng):
        optimizer.zero_grad(set_to_none=True)
        x = torch.rand(2, 2, device='cuda') * (rng.random() + random.random() + np.random.random())
        for module in modules:
            x = torch.nn.functional.dropout(module(x), p=.2, training=True)
        x.square().mean().backward()
        optimizer.step()
    torch.manual_seed(17)
    np.random.seed(17)
    random.seed(17)
    rng = random.Random(17)
    modules, optimizer = make()
    update(modules, optimizer, rng)
    state = {'optimizer': optimizer.state_dict(),
             'weights': [{k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
                         for module in modules],
             'rng': capture_rng_state(local_rng=rng, sampler=None, torch_module=torch, numpy_module=np)}
    checkpoint = save_checkpoint(destination / 'resume', 1, {'fixture': 'tiny_cuda_adamw_v1'}, state,
        model=modules[0], action_head=modules[1], proprio_projector=modules[2],
        normalization={}, checkpoint_commit=results.commit)
    update(modules, optimizer, rng)
    expected = [p.detach().clone() for module in modules for p in module.parameters()]
    _, _, saved = load_checkpoint(checkpoint, {'fixture': 'tiny_cuda_adamw_v1'})
    resumed, restored_optimizer = make()
    for module, weights in zip(resumed, saved['weights']):
        module.load_state_dict(weights)
    restored_optimizer.load_state_dict(saved['optimizer'])
    restored_rng = random.Random(0)
    restore_rng_state(saved['rng'], local_rng=restored_rng, sampler=None,
                      torch_module=torch, numpy_module=np)
    update(resumed, restored_optimizer, restored_rng)
    observed = [p for module in resumed for p in module.parameters()]
    passed = all(torch.equal(a, b) for a, b in zip(expected, observed))
    report = {'kind': 'tiny_cuda_training_resume_fixture', 'passed': passed,
              'gpu_name': torch.cuda.get_device_name(), 'artifact_path': str(destination),
              'scope': 'Two-update tiny CUDA AdamW/dropout/RNG fixture; not full-model determinism or efficacy.'}
    (destination / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    results.commit()
    if not passed:
        raise RuntimeError('Resumed tiny optimizer update differs from uninterrupted update')
    return report


@app.local_entrypoint()
def main(job: str = "train", records: str = "", steps: int = 4, seed: int = 7,
         seeds_per_split: int = 2, training_dir: str = "", weights: str = "",
         arm: str = "intact_inverse_dynamics", family: str = "dev", output: str = "",
         previous_records: str = "", initial_training_dir: str = "",
         modes: str = "worker_only,learned_checkpoint,oracle_checkpoint",
         conditions: str = "clean,recoverable_slip,ambiguous", reset_seed: int = 0,
         pilot_dir: str = "", camera_model: str = "pan_both_v1",
         cases: str = "train:pan_both_v1,dev:pan_both_v1,dev:orbit_external_v2",
         learning_rate: float = 1e-4, history_steps: int = 0, decoder_mode: str = "separate",
         grasp_tolerance: float = .055, orientation_reference: str = "reset",
         accept_held_after_timeout: bool = False, object_feedback_transport: bool = False,
         position_only_motion: bool = False, revision_goal_mode: str = "original_task",
         include_worker_baseline: bool = False, checkpoint_every: int = 25,
         resume_checkpoint: str = "", submit_only: bool = False):
    if submit_only and job not in {"train", "worker-fit"}:
        raise ValueError('submit-only currently supports train and worker-fit')
    def submit(function, *args):
        call = function.spawn(*args)
        receipt = {"kind": "modal_job_submission", "job": job,
                   "call_id": call.object_id, "app_id": app.app_id,
                   "requested_output": output, "status": "submitted"}
        path = Path(output).with_suffix('.submission.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(receipt, indent=2))
    if job == "resume-smoke":
        report = resume_smoke.remote()
    elif job == "runtime-fixture":
        report = training_runtime_fixture.remote(source_lock)
    elif job == "collect":
        report = collect.remote(seeds_per_split, source_lock, camera_model, history_steps)
    elif job == "train":
        if not records:
            raise ValueError("Pass the collected /data/.../records.jsonl path")
        role_weights = json.loads(weights) if weights else None
        if role_weights is not None and not isinstance(role_weights, dict):
            raise ValueError("weights must be a JSON object")
        arguments = (records, steps, seed, source_lock, role_weights, initial_training_dir,
                     learning_rate, checkpoint_every, resume_checkpoint)
        if submit_only:
            submit(train, *arguments)
            return
        report = train.remote(*arguments)
    elif job == "audit-training":
        report = audit_training.remote(training_dir, records, source_lock)
    elif job == "worker-fit":
        if submit_only:
            submit(worker_fit, training_dir, records, source_lock)
            return
        report = worker_fit.remote(training_dir, records, source_lock)
    elif job == "transfer":
        report = transfer.remote(records, arm, steps, seed, source_lock)
    elif job == "evaluate-worker":
        report = evaluate_worker.remote(training_dir, family, source_lock, records, reset_seed, camera_model, history_steps)
    elif job == "audit-data":
        report = audit_data.remote(records, previous_records)
    elif job == "checkpoint-pilot":
        report = checkpoint_pilot.remote(training_dir, family, modes, conditions, source_lock, reset_seed, camera_model, history_steps, revision_goal_mode)
    elif job == "audit-checkpoints":
        report = audit_checkpoints.remote(pilot_dir, modes)
    elif job == "replay-supervision":
        report = replay_supervision.remote(pilot_dir, records, source_lock)
    elif job == "correction-pilot":
        report = correction_pilot.remote(pilot_dir, grasp_tolerance, orientation_reference, accept_held_after_timeout, object_feedback_transport,
                                         position_only_motion=position_only_motion)
    elif job == "correction-geometry":
        report = correction_pilot.remote(pilot_dir, diagnostics_only=True)
    elif job == "revision-goal-records":
        report = revision_goal_records.remote(records, previous_records, revision_goal_mode)
    elif job == "goal-message-pilot":
        report = goal_message_pilot.remote(training_dir, source_lock, include_worker_baseline)
    elif job == "physics-diagnostic":
        report = physics_diagnostic.remote(pilot_dir)
    elif job == "correction-records":
        report = correction_records.remote(pilot_dir, records, seed)
    elif job == "policy-correction-pilot":
        report = policy_correction_pilot.remote(pilot_dir, training_dir, source_lock)
    elif job == "camera-diagnostic":
        report = camera_diagnostic.remote()
    elif job == "worker-matrix":
        report = worker_matrix.remote(training_dir, records, cases, reset_seed, source_lock, history_steps)
    elif job == "supervisor-probe":
        report = supervisor_probe.remote(training_dir, records, seed, source_lock, decoder_mode)
    elif job == "inverse-baseline":
        report = inverse_baseline.remote(records)
    elif job == "checkpoint-comparison":
        report = compare_checkpoints.remote(pilot_dir)
    elif job == "prepare-frame-calibration":
        report = prepare_frame_calibration.remote(records)
    elif job == "semantic-attention":
        report = semantic_attention.remote(records, training_dir, source_lock)
    else:
        raise ValueError("job must be runtime-fixture, collect, train, audit-training or transfer")
    Path("artifacts").mkdir(exist_ok=True)
    suffix = f"-{arm}" if job == "transfer" else f"-{family}" if job == "evaluate-worker" else ""
    output_path = Path(output) if output else Path("artifacts") / f"research-{job}{suffix}-{steps}-seed{seed}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    display = {key: value for key, value in report.items() if key not in {"qa_before", "qa_after", "episodes", "snapshots"}}
    if job == "train":
        display = {key: report[key] for key in ["steps", "seed", "normalization_key", "train_loss_mean",
                   "heldout_loss_before", "heldout_loss_after", "supervisor_test_confusion", "artifact_path"]}
    if job == "supervisor-probe":
        display = {key: report[key] for key in ("kind", "splits", "sources_by_split",
            "core_components_byte_identical", "claims", "artifact_path")}
    if job == "inverse-baseline":
        display = {key: value for key, value in report.items() if key != "predictions"}
    if job == "semantic-attention":
        display = {'artifact_path': report['artifact_path'], 'checkpoints': [
            {'checkpoint': item['checkpoint'], 'worker_restored': item['worker_prediction_restored_exactly'],
             'accuracy': {backend: {group: values['accuracy'] for group, values in result['groups'].items()}
                          for backend, result in item['backends'].items()}}
            for item in report['checkpoints']]}
    if job == "collect":
        display["episodes"] = [{key: episode[key] for key in
                                ("split", "condition", "success", "recovered", "steps")}
                               for episode in report["episodes"]]
    if job == "checkpoint-pilot":
        display["episodes"] = [{key: episode.get(key) for key in
                               ("mode", "condition", "success", "physical_steps", "fault_valid", "stop_reason")}
                               for episode in report["episodes"]]
    if job == "transfer":
        display.update(qa_before=report["qa_before"]["accuracy"], qa_after=report["qa_after"]["accuracy"])
        display.pop("losses", None)
    if job == "evaluate-worker" and report.get("supervisor_offline"):
        display["supervisor_offline"] = {key: value for key, value in report["supervisor_offline"].items()
                                         if key not in {"rows", "confusion"}}
    if job == "worker-matrix":
        display["cases"] = [{"camera_model": case["camera_model"],
            "episodes": [{key: episode.get(key) for key in
                          ("family", "seed", "success", "physical_steps", "reason")}
                         for episode in case["episodes"]],
            "supervisor_offline": ({key: value for key, value in case["supervisor_offline"].items()
                                     if key not in {"rows", "confusion"}}
                                    if case.get("supervisor_offline") else None)} for case in report["cases"]]
    if isinstance(display.get("result"), dict):
        display["result"] = dict(display["result"])
        terminal = display["result"].get("terminal_verification")
        if isinstance(terminal, dict):
            display["result"]["terminal_verification"] = {k: v for k, v in terminal.items() if k != "trace"}
    if job == "worker-fit":
        display.pop("rows", None)
        display.pop("prediction_seconds", None)
    print(json.dumps(display, indent=2))
