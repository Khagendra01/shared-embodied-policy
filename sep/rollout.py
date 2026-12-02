"""GPU-only OpenVLA-OFT LIBERO rollouts with auditable per-step artifacts.

The runtime is expected to have the upstream OpenVLA-OFT checkout on ``sys.path``
and LIBERO configured. Heavy simulation/model dependencies are imported lazily.
"""

from __future__ import annotations

import json
import importlib.metadata
import os
import platform
import time
from pathlib import Path
from typing import Any


def run_policy_rollouts(
    checkpoint_path: str,
    output_dir: str,
    task_indices: list[int],
    reset_indices: list[int],
    seed: int = 7,
    max_steps: int = 220,
    pilot_mode: str = "baseline",
    inject_slip: bool = False,
) -> dict[str, Any]:
    """Run fixed-state LIBERO-Spatial evaluations using upstream OFT policy code.

    Each requested task is evaluated at each requested default initial-state
    index. The resulting episode count is capped at ten to keep remote jobs
    bounded. ``done`` from the simulator is the success signal, matching OFT.
    """
    if not task_indices or not reset_indices:
        raise ValueError("task_indices and reset_indices must both be non-empty")
    if any(type(i) is not int or i < 0 or i > 9 for i in task_indices):
        raise ValueError("task_indices must contain integers in [0, 9]")
    if any(type(i) is not int or i < 0 or i >= 10 for i in reset_indices):
        raise ValueError("reset_indices must contain integers in [0, 9]")
    if len(set(task_indices)) != len(task_indices) or len(set(reset_indices)) != len(reset_indices):
        raise ValueError("task_indices and reset_indices must not contain duplicates")
    if len(task_indices) * len(reset_indices) > 10:
        raise ValueError("at most 10 total episodes are allowed")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if pilot_mode not in {"baseline", "worker_only", "oracle"}:
        raise ValueError("pilot_mode must be baseline, worker_only, or oracle")
    if pilot_mode != "baseline" and any(i != 0 for i in task_indices):
        raise ValueError("checkpoint pilot modes are supported only for task index 0")
    if pilot_mode == "baseline" and inject_slip:
        raise ValueError("inject_slip requires worker_only or oracle pilot mode")
    max_steps = min(max_steps, 300)

    try:
        import numpy as np
        import torch
        import imageio.v2 as imageio
        from PIL import Image
        from libero.libero import benchmark
        from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model, prepare_observation, process_action
        from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
        from experiments.robot.robot_utils import get_action, get_image_resize_size, set_seed_everywhere
        from prismatic.vla.constants import NUM_ACTIONS_CHUNK
        if pilot_mode != "baseline":
            from sep.checkpoint_pilot import CheckpointPilot
    except ImportError as exc:
        raise RuntimeError(
            "OpenVLA-OFT, PyTorch/CUDA, imageio, Pillow, and LIBERO dependencies must be installed "
            "in the remote runtime; no local dependency installation is attempted"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("run_policy_rollouts requires an available CUDA GPU")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    episode_dir = output / "episodes"
    episode_dir.mkdir(exist_ok=True)

    cfg = GenerateConfig(
        pretrained_checkpoint=str(checkpoint_path), task_suite_name="libero_spatial",
        use_proprio=True, center_crop=True, num_open_loop_steps=NUM_ACTIONS_CHUNK,
        num_steps_wait=10, env_img_res=256, use_wandb=False, seed=seed,
    )
    set_seed_everywhere(seed)
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
    model.eval()
    resize_size = get_image_resize_size(cfg)
    suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    episodes: list[dict[str, Any]] = []
    environments = []
    all_query_latencies: list[float] = []

    try:
        for task_idx in task_indices:
            task = suite.get_task(task_idx)
            states = suite.get_task_init_states(task_idx)
            for reset_idx in reset_indices:
                if reset_idx >= len(states):
                    raise IndexError(f"reset index {reset_idx} unavailable for task {task_idx} ({len(states)} states)")
                episode_id = f"task_{task_idx:02d}_reset_{reset_idx:02d}"
                ep_dir = episode_dir / episode_id
                ep_dir.mkdir(exist_ok=True)
                initial_state = np.asarray(states[reset_idx])
                np.save(ep_dir / "initial_state.npy", initial_state)
                env, task_description = get_libero_env(task, cfg.model_family, resolution=256)
                environments.append(env)
                # OFT deliberately seeds each environment with 0, including fixed-state evals.
                env_seed = 0
                env.seed(env_seed)
                episode_started = time.perf_counter()
                env.reset()
                obs = env.set_init_state(initial_state)
                for _ in range(10):
                    obs, _, done, _ = env.step(get_libero_dummy_action(cfg.model_family))
                    if done:
                        break
                pilot = CheckpointPilot(pilot_mode) if pilot_mode != "baseline" else None
                if pilot is not None:
                    pilot.set_initial_bowl(obs.get("akita_black_bowl_1_pos"))

                # Match upstream get_libero_image orientation (180 degree rotation).
                first_img = obs["agentview_image"][::-1, ::-1].copy()
                Image.fromarray(first_img).save(ep_dir / "first.png")
                frames: list[Any] = []
                latencies: list[float] = []
                command_latencies: list[float] = []
                queue: list[Any] = []
                success = bool(done)
                steps = 0
                actions_path = ep_dir / "actions.jsonl"
                state_path = ep_dir / "eval-state.jsonl"
                pilot_path = ep_dir / "pilot-events.jsonl"
                pilot_events_written = 0
                executor_events_written = 0
                try:
                    known_body_names = env.sim.model.body_names
                    if callable(known_body_names):
                        known_body_names = known_body_names()
                    known_body_names = [n.decode() if isinstance(n, bytes) else str(n) for n in known_body_names]
                    obj_of_interest_names = [name for name in known_body_names if "obj" in name.lower()]
                    body_name_error = None
                except (AttributeError, TypeError, ValueError) as exc:
                    known_body_names = []
                    obj_of_interest_names = []
                    body_name_error = f"{type(exc).__name__}: {exc}"
                with actions_path.open("w", encoding="utf-8") as stream, state_path.open("w", encoding="utf-8") as state_stream, pilot_path.open("w", encoding="utf-8") as pilot_stream:
                    state_stream.write(json.dumps({
                        "type": "metadata", "access": "evaluator_only",
                        "object_body_names": obj_of_interest_names,
                        "unknown_object_names": ([f"<body-enumeration-unavailable:{body_name_error}>"]
                                                 if body_name_error else []),
                    }, separators=(",", ":")) + "\n")
                    state_stream.flush()
                    if pilot is not None:
                        pilot_stream.write(json.dumps({"type": "metadata", "pilot_mode": pilot_mode,
                                                       "evaluator_access": "evaluator_only"}) + "\n")
                        pilot_stream.flush()
                    while not success and steps < max_steps:
                        command_started = time.perf_counter()
                        if pilot is not None:
                            eef_now = obs.get("robot0_eef_pos")
                            if eef_now is not None and pilot.observe_lift(float(eef_now[2])):
                                def fresh_obs():
                                    for candidate in (env, getattr(env, "env", None)):
                                        getter = getattr(candidate, "_get_observations", None) if candidate is not None else None
                                        if getter is not None:
                                            try:
                                                return getter(force_update=True)
                                            except TypeError:
                                                return getter()
                                    return env.get_observation()
                                obs, clear_queue, injected_frames, consumed, held = pilot.step_hook(
                                    env, obs, inject=inject_slip,
                                    action_transform=lambda raw, family: process_action(np.asarray(raw, dtype=float), family),
                                    fresh_observation=fresh_obs, max_physical_steps=max_steps - steps,
                                )
                                frames.extend(injected_frames)
                                steps += consumed
                                if clear_queue:
                                    queue.clear()
                                for event in pilot.events[pilot_events_written:]:
                                    pilot_stream.write(json.dumps(event, separators=(",", ":")) + "\n")
                                    if event.get("type") == "injected_action":
                                        stream.write(json.dumps({"type": "pilot_action", **event,
                                                                 "step": steps - consumed + event["step_offset"]},
                                                                separators=(",", ":")) + "\n")
                                pilot_stream.flush()
                                stream.flush()
                                pilot_events_written = len(pilot.events)
                                for event in pilot.executor.events[executor_events_written:]:
                                    pilot_stream.write(json.dumps({"type": "executor_event", **event.as_dict()}, separators=(",", ":")) + "\n")
                                pilot_stream.flush()
                                executor_events_written = len(pilot.executor.events)
                                stream.write(json.dumps({"type": "pilot_hook", "step": steps,
                                                         "mode": pilot_mode, "clear_policy_queue": clear_queue,
                                                         "injected_sim_steps": consumed, "oracle_held": held,
                                                         "evaluator_access": "evaluator_only"},
                                                        separators=(",", ":")) + "\n")
                                stream.flush()
                                if steps >= max_steps:
                                    break
                        if pilot is not None and not pilot.executor.worker_may_run:
                            raise RuntimeError("checkpoint pilot is still blocked; refusing policy action execution")
                        numeric_state: dict[str, list[float]] = {}
                        for key, value in obs.items():
                            if key.endswith(("_pos", "_quat")) or key == "robot0_gripper_qpos":
                                try:
                                    array = np.asarray(value, dtype=float)
                                except (TypeError, ValueError):
                                    continue
                                if array.size and np.isfinite(array).all():
                                    numeric_state[key] = array.tolist()
                        object_body_names: list[str] = []
                        object_body_positions: dict[str, list[float]] = {}
                        unknown_object_names: list[str] = []
                        try:
                            # Keep all simulator object bodies so later analysis can detect lift and slip.
                            object_body_names = obj_of_interest_names
                            for name in object_body_names:
                                try:
                                    body_id = env.sim.model.body_name2id(name)
                                    position = np.asarray(env.sim.data.body_xpos[body_id], dtype=float)
                                    if position.shape == (3,) and np.isfinite(position).all():
                                        object_body_positions[name] = position.tolist()
                                    else:
                                        unknown_object_names.append(name)
                                except (KeyError, ValueError, IndexError, AttributeError):
                                    unknown_object_names.append(name)
                        except (AttributeError, TypeError, ValueError) as exc:
                            unknown_object_names.append(f"<body-enumeration-unavailable:{type(exc).__name__}>")
                        state_stream.write(json.dumps({
                            "type": "observation_state", "step": steps, "timestamp_s": time.time(),
                            "simulator_done": bool(success), "lowdim": numeric_state,
                            "object_body_names": object_body_names,
                            "object_body_positions": object_body_positions,
                            "unknown_object_names": unknown_object_names,
                        }, separators=(",", ":")) + "\n")
                        state_stream.flush()
                        observation, frame = prepare_observation(obs, resize_size)
                        frames.append(frame)
                        if not queue:
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            raw_chunk = get_action(
                                cfg, model, observation, task_description, processor=processor,
                                action_head=action_head, proprio_projector=proprio_projector,
                                noisy_action_projector=noisy_action_projector, use_film=cfg.use_film,
                            )
                            torch.cuda.synchronize()
                            latency = time.perf_counter() - t0
                            latencies.append(latency)
                            all_query_latencies.append(latency)
                            raw = np.asarray(raw_chunk, dtype=float)
                            if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] != 7:
                                raise ValueError(f"invalid policy action chunk shape {raw.shape}; expected (N, 7)")
                            if not np.isfinite(raw).all():
                                raise ValueError("policy action chunk contains non-finite values")
                            queue = [np.asarray(a, dtype=float) for a in raw_chunk]
                            stream.write(json.dumps({"type": "policy_chunk", "step": steps,
                                                     "timestamp_s": time.time(), "latency_s": latency,
                                                     "raw_policy_chunk": raw.tolist()}, separators=(",", ":")) + "\n")
                            stream.flush()
                        raw_action = queue.pop(0)
                        if raw_action.shape != (7,) or not np.isfinite(raw_action).all():
                            raise ValueError(f"invalid policy action shape or values: {raw_action!r}")
                        executed = np.asarray(process_action(raw_action.copy(), cfg.model_family), dtype=float)
                        if executed.shape != (7,) or not np.isfinite(executed).all():
                            raise ValueError(f"invalid processed action shape or values: {executed!r}")
                        command_latency = time.perf_counter() - command_started
                        command_latencies.append(command_latency)
                        stream.write(json.dumps({"type": "executed_action", "step": steps,
                                                 "timestamp_s": time.time(), "sensor_to_command_s": command_latency,
                                                 "raw_action": raw_action.tolist(),
                                                 "executed_action": executed.tolist()}, separators=(",", ":")) + "\n")
                        stream.flush()
                        obs, reward, done, info = env.step(executed.tolist())
                        steps += 1
                        success = bool(done)

                last_img = obs["agentview_image"][::-1, ::-1].copy()
                Image.fromarray(last_img).save(ep_dir / "last.png")
                with imageio.get_writer(str(ep_dir / "rollout.mp4"), fps=30) as writer:
                    for frame in frames:
                        writer.append_data(frame)
                episode_wallclock_s = time.perf_counter() - episode_started
                sorted_latency = sorted(latencies)
                p50 = float(np.percentile(sorted_latency, 50)) if sorted_latency else None
                p95 = float(np.percentile(sorted_latency, 95)) if sorted_latency else None
                episodes.append({"episode_id": episode_id, "task_index": task_idx,
                                 "reset_index": reset_idx, "task_description": task_description,
                                 "success": success, "steps": steps, "max_steps": max_steps,
                                 "latency_p50_s": p50, "latency_p95_s": p95,
                                 "sensor_to_command_p50_s": float(np.percentile(command_latencies, 50)) if command_latencies else None,
                                 "sensor_to_command_p95_s": float(np.percentile(command_latencies, 95)) if command_latencies else None,
                                 "episode_wallclock_s": episode_wallclock_s, "env_seed": env_seed,
                                 "policy_queries": len(latencies), "pilot_mode": pilot_mode,
                                 "pilot_events": pilot.events if pilot is not None else [],
                                 "interventions": sum(bool(event.get("intervention")) for event in pilot.events) if pilot is not None else 0,
                                 "artifacts": {
                                     "video": str(ep_dir / "rollout.mp4"),
                                     "actions": str(ep_dir / "actions.jsonl"),
                                     "evaluator_state": str(state_path),
                                     "evaluator_state_access": "evaluator_only",
                                     "pilot_events": str(pilot_path) if pilot is not None else None,
                                     "initial_state": str(ep_dir / "initial_state.npy"),
                                     "first_frame": str(ep_dir / "first.png"),
                                     "last_frame": str(ep_dir / "last.png")}})
                print(f"episode complete task={task_idx} reset={reset_idx} mode={pilot_mode} success={success} steps={steps}", flush=True)
                env.close()
                environments.remove(env)
    finally:
        for env in environments:
            try:
                env.close()
            except Exception:
                pass

    package_names = ("torch", "transformers", "timm", "libero", "robosuite", "imageio", "Pillow", "numpy")
    package_metadata: dict[str, str | None] = {}
    for package in package_names:
        try:
            package_metadata[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_metadata[package] = None
    report: dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path), "suite": "libero_spatial",
        "seed": seed, "requested_max_steps": max_steps, "pilot_mode": pilot_mode,
        "inject_slip": bool(inject_slip), "episodes": episodes,
        "aggregate": {"episode_count": len(episodes),
                      "success_count": sum(e["success"] for e in episodes),
                      "success_rate": (sum(e["success"] for e in episodes) / len(episodes)) if episodes else 0.0,
                      "latency_p50_s": float(np.percentile(all_query_latencies, 50)) if all_query_latencies else None,
                      "latency_p95_s": float(np.percentile(all_query_latencies, 95)) if all_query_latencies else None},
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
                    "gpu": torch.cuda.get_device_name(0), "numpy": np.__version__,
                    "packages": package_metadata},
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
