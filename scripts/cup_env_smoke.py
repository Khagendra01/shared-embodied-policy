"""Run the custom LIBERO mug-to-tray oracle on a pinned Modal T4 image."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal


app = modal.App("sep-cup-env-smoke")
results = modal.Volume.from_name("sep-results", create_if_missing=True, version=2)


def _image():
    lock_path = Path(os.environ.get("SEP_LOCK_FILE", "configs/sources.lock.json"))
    lock = json.loads(lock_path.read_text())
    commit = lock["repositories"]["libero"]["commit"]
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "libegl1", "libgl1", "libgles2", "libglib2.0-0")
        .pip_install("numpy==1.26.4", "torch==2.2.0", "robosuite==1.4.1",
                     "mujoco==2.3.7", "numba==0.59.1", "bddl==1.0.1",
                     "easydict==1.13", "gym==0.25.2", "cloudpickle==2.2.1",
                     "pyyaml==6.0.2", "imageio==2.34.2", "matplotlib==3.8.4")
        .run_commands(
            "git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/LIBERO",
            f"git -C /opt/LIBERO checkout {commit}",
            "pip install --no-deps -e /opt/LIBERO",
        )
        .pip_install("future==0.18.3")
        .pip_install("imageio-ffmpeg==0.5.1")
        .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
              "LIBERO_CONFIG_PATH": "/tmp/libero-config",
              "PYTHONPATH": "/opt/LIBERO:/opt/cup-project"})
        .add_local_dir("sep", remote_path="/opt/cup-project/sep")
    )


image = _image() if modal.is_local() else None


@app.function(image=image, gpu="T4", timeout=300, retries=0, max_containers=1,
              volumes={"/results": results})
def run_smoke(conditions: list[str], max_steps: int = 500, grasp_sweep: bool = False,
              family: str = "train"):
    import sys
    sys.path[:0] = ["/opt/LIBERO", "/opt/cup-project"]
    import numpy as np
    import imageio.v2 as imageio
    from pathlib import Path
    from sep.cup_env import CupToTrayEnv

    root = Path("/opt/LIBERO/libero/libero")
    import yaml
    config_dir = Path(os.environ["LIBERO_CONFIG_PATH"])
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.yaml").write_text(yaml.safe_dump({
        "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"), "assets": str(root / "assets"),
        "datasets": "/tmp/libero-datasets"}))

    report = {"kind": "custom_cup_env_smoke", "gpu": "T4", "conditions": [],
              "asset_names": ["red_coffee_mug", "wooden_tray"]}
    video_frames = []
    if grasp_sweep:
        offsets = [(-0.015, 0., 0.), (0., 0., 0.), (0.015, 0., 0.)]
        report["grasp_sweep"] = []
        for height in (-0.01, 0.01, 0.03):
            for x_offset, y_offset, yaw_command in offsets:
                env = CupToTrayEnv(family, 0, "clean", resolution=256)
                try:
                    env.reset()
                    env._rollout_max_steps = 250
                    transitions = []
                    frames = [env._actor_observation()["agentview_image"]]
                    env._hold(-1., 30, "initial_settle", transitions, frames, None)
                    env._initial_cup_z = env._position("red_coffee_mug_1")[2]
                    trace = []
                    def sweep_trace(row):
                        trace.append({"step": row["step"], "phase": row["phase"],
                                      "eef_position_m": list(row["obs"]["robot0_eef_pos"]),
                                      "eef_quaternion": np.asarray(row["obs"]["robot0_eef_quat"]).tolist(),
                                      "gripper_qpos": np.asarray(row["obs"]["robot0_gripper_qpos"]).tolist(),
                                      "cup_position_m": env._position("red_coffee_mug_1")})
                    geometry = env._base_env().sim
                    mesh_id = next(i for i in range(geometry.model.ngeom)
                                   if geometry.model.geom_id2name(i) == "red_coffee_mug_1_g0")
                    center = [float(v) for v in geometry.data.geom_xpos[mesh_id]]
                    grasped = env._pickup(transitions, frames, sweep_trace,
                        grasp_height_offset=height, grasp_xy_offset=(x_offset, y_offset),
                        wrist_yaw_command=yaw_command, grasp_tolerance=0.055)
                    video_frames.extend(frames)
                    report["grasp_sweep"].append({
                        "mesh_center_m_after_settle": center,
                        "height_offset_m": height,
                        "xy_offset_m": [x_offset, y_offset],
                        "wrist_yaw_normalized_command": yaw_command,
                        "steps": env.steps, "grasped_and_lifted": grasped,
                        "mug_position_after_lift_m": env._position("red_coffee_mug_1"),
                        "events": [{"type": "held" if grasped else "not_held",
                                    "evaluator_access": "evaluator_only"}],
                        "trace_evaluator_only": trace,
                        "camera_calibration": env._camera_calibration()})
                finally:
                    env.close()
        report["success"] = any(row["grasped_and_lifted"] for row in report["grasp_sweep"])
        report["recovered"] = False
        report["steps"] = sum(row["steps"] for row in report["grasp_sweep"])
        report["frames"] = len(video_frames)
        report["transitions"] = []
        report["events"] = []
        report["task_spec"] = {"family": family, "scene_seed": 0,
                                "condition": "clean", "objects": report["asset_names"]}
        report["camera_calibration"] = report["grasp_sweep"][-1]["camera_calibration"]
        destination = Path("/results") / (("cup-env-smoke-sweep" if grasp_sweep else "cup-env-smoke-" + "-".join(conditions)) + "-" + family)
        destination.mkdir(exist_ok=True)
        if video_frames:
            with imageio.get_writer(destination / "grasp-sweep.mp4", fps=20) as writer:
                for frame in video_frames:
                    writer.append_data(np.asarray(frame))
        report["remote_video_path"] = str(destination / "grasp-sweep.mp4")
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        results.commit()
        return report
    destination = Path("/results") / (("cup-env-smoke-sweep" if grasp_sweep else "cup-env-smoke-" + "-".join(conditions)) + "-" + family)
    destination.mkdir(exist_ok=True)
    diagnostic_dir = destination / "contact-diagnostics"
    diagnostic_dir.mkdir(exist_ok=True)
    for condition in conditions:
        env = CupToTrayEnv(family, 0, condition, resolution=256)
        try:
            obs = env.reset()
            sim = env._base_env().sim
            model, data = sim.model, sim.data
            geom_rows = []
            for object_name in ("red_coffee_mug_1", "wooden_tray_1"):
                body_id = env._base_env().obj_body_id[object_name]
                body_ids = {body_id}
                for candidate in range(model.nbody):
                    current = candidate
                    while current > 0:
                        if current == body_id:
                            body_ids.add(candidate)
                            break
                        current = int(model.body_parentid[current])
                geom_ids = [i for i in range(model.ngeom)
                            if model.geom_bodyid[i] in body_ids]
                geom_pos = np.asarray([data.geom_xpos[i] for i in geom_ids])
                geom_half = np.asarray([model.geom_size[i] for i in geom_ids])
                geom_radius = np.asarray([model.geom_rbound[i] for i in geom_ids])
                root_quat = data.body_xquat[body_id].tolist()
                geom_rows.append({"object": object_name,
                                  "body_position_m": env._position(object_name),
                                  "body_quaternion_wxyz": root_quat,
                                  "geom_ids": geom_ids,
                                  "geom_names": [model.geom_id2name(i) for i in geom_ids],
                                  "geom_sizes_m": [model.geom_size[i].tolist() for i in geom_ids],
                                  "geom_positions_m": [data.geom_xpos[i].tolist() for i in geom_ids],
                                  "geom_rbound_m": geom_radius.tolist(),
                                  "approx_geom_bounds_min_m": (geom_pos - geom_radius[:, None]).min(axis=0).tolist(),
                                  "approx_geom_bounds_max_m": (geom_pos + geom_radius[:, None]).max(axis=0).tolist()})
            robot = env._base_env().robots[0]
            gripper = robot.gripper
            site_rows = []
            for site_id in range(model.nsite):
                site_name = model.site_id2name(site_id)
                if "finger" in site_name.lower() or "grip_site" in site_name.lower():
                    site_rows.append({"name": site_name,
                                      "position_m": data.site_xpos[site_id].tolist()})
            diagnostics = {"reset_eef_position_m": np.asarray(obs["robot0_eef_pos"]).tolist(),
                           "reset_eef_quaternion": np.asarray(obs["robot0_eef_quat"]).tolist(),
                           "reset_cup_position_m": env._position("red_coffee_mug_1"),
                           "reset_tray_position_m": env._position("wooden_tray_1"),
                           "mug_and_tray_geometry": geom_rows,
                           "gripper_sites": site_rows,
                           "controller_translation_scale_m": list(env._scale),
                           "controller_input_min": np.asarray(
                               getattr(robot.controller, "input_min", [])).tolist(),
                           "controller_input_max": np.asarray(
                               getattr(robot.controller, "input_max", [])).tolist(),
                           "initial_image_shape": list(obs["agentview_image"].shape),
                           "approach_occlusion": bool(env._occlusion_active)}
            trace = []
            saved_snapshots = set()
            def trace_transition(row):
                # oracle_rollout performs another hard reset; never retain the
                # pre-reset MjData object when reading contact geometry.
                current_sim = env._base_env().sim
                model, data = current_sim.model, current_sim.data
                finger_bodies = {}
                for body_id, body_name in enumerate(model.body_names):
                    if "finger" in body_name.lower() or "gripper" in body_name.lower():
                        finger_bodies[body_name] = data.body_xpos[body_id].tolist()
                finger_geoms = []
                for geom_id in range(model.ngeom):
                    geom_name = model.geom_id2name(geom_id) or ""
                    body_name = model.body_id2name(int(model.geom_bodyid[geom_id])) or ""
                    if "finger" in geom_name.lower() or "finger" in body_name.lower():
                        finger_geoms.append({"geom": geom_name, "body": body_name,
                            "position_m": data.geom_xpos[geom_id].tolist(),
                            "half_size_m": model.geom_size[geom_id].tolist(),
                            "rotation_world_from_geom": data.geom_xmat[geom_id].reshape(3, 3).tolist()})
                mug_contacts = []
                for contact_index in range(data.ncon):
                    contact = data.contact[contact_index]
                    geom_a, geom_b = (model.geom_id2name(int(contact.geom1)),
                                      model.geom_id2name(int(contact.geom2)))
                    body_a = model.body_id2name(int(model.geom_bodyid[int(contact.geom1)]))
                    body_b = model.body_id2name(int(model.geom_bodyid[int(contact.geom2)]))
                    mug_pair = ("red_coffee_mug_1" in (geom_a or "") or
                                "red_coffee_mug_1" in (geom_b or ""))
                    gripper_pair = any("gripper" in str(name).lower() or "finger" in str(name).lower()
                                       for name in (geom_a, geom_b, body_a, body_b))
                    if mug_pair and gripper_pair:
                        mug_contacts.append({"geom_a": geom_a, "body_a": body_a,
                                             "geom_b": geom_b, "body_b": body_b,
                                             "distance_m": float(contact.dist)})
                snapshot_key = None
                if row["phase"] == "grasp_position" and "open" not in saved_snapshots:
                    snapshot_key = "open"
                elif row["phase"] == "grasp_close" and "closed" not in saved_snapshots:
                    snapshot_key = "closed"
                if snapshot_key:
                    for field, suffix in (("agentview_image", "top"),
                                          ("robot0_eye_in_hand_image", "wrist")):
                        if field in row["obs"]:
                            imageio.imwrite(diagnostic_dir / f"{condition}-{snapshot_key}-{suffix}.png",
                                            np.asarray(row["obs"][field]))
                    saved_snapshots.add(snapshot_key)
                trace.append({"step": row["step"], "phase": row["phase"],
                              "eef_position_m": list(row["obs"]["robot0_eef_pos"]),
                              "eef_quaternion": np.asarray(row["obs"]["robot0_eef_quat"]).tolist(),
                              "gripper_qpos": np.asarray(row["obs"]["robot0_gripper_qpos"]).tolist(),
                              "cup_position_m": env._position("red_coffee_mug_1"),
                              "finger_body_positions_m": finger_bodies,
                              "finger_geoms": finger_geoms,
                              "mug_contact_pairs": mug_contacts})
            result = env.oracle_rollout(max_steps=max_steps, callback=trace_transition)
            video_frames.extend(result["frames"])
            report["conditions"].append({"condition": condition,
                "success": result["success"], "recovered": result["recovered"],
                "steps": result["steps"], "events": result["events"],
                "diagnostics": diagnostics,
                "transition_phases": [row["phase"] for row in result["transitions"]],
                "action_sources": {source: sum(row["action_source"] == source
                                          for row in result["transitions"])
                                   for source in ("expert", "intervention")},
                "checkpoint_labels": [row["checkpoint_decision_evaluator_only"]
                                       for row in result["transitions"]
                                       if "checkpoint_decision_evaluator_only" in row],
                "transition_trace_evaluator_only": trace,
                "task_spec": result["task_spec"],
                "camera_calibration": result["camera_calibration"]})
        finally:
            env.close()
    if video_frames:
        with imageio.get_writer(destination / "oracle.mp4", fps=20) as writer:
            for frame in video_frames:
                writer.append_data(np.asarray(frame))
    report["remote_video_path"] = str(destination / "oracle.mp4") if video_frames else None
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    results.commit()
    return report


@app.local_entrypoint()
def main(condition: str = "clean", max_steps: int = 500, grasp_sweep: bool = False,
         family: str = "train"):
    report = run_smoke.remote([condition], max_steps=max_steps, grasp_sweep=grasp_sweep, family=family)
    Path("artifacts").mkdir(exist_ok=True)
    suffix = ("sweep" if grasp_sweep else condition) + ("-" + family if family != "train" else "")
    Path(f"artifacts/cup-env-smoke-{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"conditions": [{k: c[k] for k in ("condition", "success", "steps", "events")}
                                     for c in report.get("conditions", [])],
                      "remote_video_path": report.get("remote_video_path")}, indent=2))
