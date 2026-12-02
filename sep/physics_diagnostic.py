"""Replay-only geometry diagnostic for a failed privileged correction.

The artifact is intended to explain physical contact outcomes. It creates no
labels or training data and does not claim that any measured geometry alone
explains a failed correction.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


def _finite_list(values: Any) -> list[float] | None:
    try:
        result = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError):
        return None
    return result if all(math.isfinite(value) for value in result) else None


def _robot_joints(base: Any, sim: Any) -> dict[str, Any]:
    model, data = sim.model, sim.data
    joints = []
    try:
        count = int(model.njnt)
    except (AttributeError, TypeError, ValueError):
        return {"available": False, "reason": "model joint metadata unavailable", "joints": []}
    for joint_id in range(count):
        try:
            name = model.joint_id2name(joint_id) or ""
            if not name.startswith("robot0_"):
                continue
            qpos_adr = int(model.jnt_qposadr[joint_id])
            joint_type = int(model.jnt_type[joint_id])
            qpos_size = {0: 7, 1: 4, 2: 1, 3: 1}.get(joint_type, 1)
            qpos = _finite_list(data.qpos[qpos_adr:qpos_adr + qpos_size])
            limited = bool(model.jnt_limited[joint_id])
            qrange = _finite_list(model.jnt_range[joint_id]) if limited else None
            joints.append({"name": name, "type_id": joint_type,
                           "qpos": qpos, "range": qrange, "limited": limited})
        except (AttributeError, IndexError, TypeError, ValueError):
            continue
    return {"available": bool(joints), "joints": joints,
            "reason": None if joints else "no robot0-prefixed joint metadata found"}


def _aabb_for_geom(model: Any, data: Any, geom_id: int, geom_type: int,
                   position: list[float], rotation: list[float], size: list[float]) -> dict[str, Any]:
    """Compute exact primitive bounds or compiled-mesh bounds; use rbound only as fallback."""
    import numpy as np
    center = np.asarray(position, dtype=float)
    matrix = np.asarray(rotation, dtype=float).reshape(3, 3)
    dims = np.asarray(size, dtype=float)
    abs_matrix = np.abs(matrix)
    if geom_type == 2:  # sphere
        extent = np.full(3, dims[0])
        method = "sphere_exact"
    elif geom_type == 3:  # capsule, local axis z with hemispherical caps
        extent = dims[0] + dims[1] * np.abs(matrix[:, 2])
        method = "capsule_exact"
    elif geom_type == 5:  # cylinder, local axis z
        extent = dims[0] * np.sqrt(matrix[:, 0] ** 2 + matrix[:, 1] ** 2) + dims[1] * np.abs(matrix[:, 2])
        method = "cylinder_exact"
    elif geom_type == 4:  # ellipsoid
        extent = np.sqrt((matrix ** 2) @ (dims[:3] ** 2))
        method = "ellipsoid_exact"
    elif geom_type == 6:  # box half-sizes
        extent = abs_matrix @ dims[:3]
        method = "box_exact"
    elif geom_type == 7:  # mesh: transform compiled model vertices
        try:
            mesh_id = int(model.geom_dataid[geom_id])
            address = int(model.mesh_vertadr[mesh_id])
            count = int(model.mesh_vertnum[mesh_id])
            vertices = np.asarray(model.mesh_vert[address:address + count], dtype=float).reshape(-1, 3)
            if not len(vertices) or not np.isfinite(vertices).all():
                raise ValueError("mesh vertices unavailable")
            world = vertices @ matrix.T + center
            low, high = world.min(axis=0), world.max(axis=0)
            return {"min_world_m": low.tolist(), "max_world_m": high.tolist(),
                    "method": "compiled_mesh_vertices_transformed_to_world"}
        except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
            try:
                radius = float(model.geom_rbound[geom_id])
                if not math.isfinite(radius) or radius < 0:
                    raise ValueError("invalid mesh bounding radius")
                extent = np.full(3, radius)
                method = "mesh_rbound_sphere_approximation"
            except (AttributeError, IndexError, TypeError, ValueError):
                return {"min_world_m": None, "max_world_m": None,
                        "method": "unavailable", "reason": "mesh vertices and rbound unavailable"}
    else:
        try:
            radius = float(model.geom_rbound[geom_id])
            if not math.isfinite(radius) or radius < 0:
                raise ValueError("invalid bounding radius")
            extent = np.full(3, radius)
            method = f"geom_type_{geom_type}_rbound_sphere_approximation"
        except (AttributeError, IndexError, TypeError, ValueError):
            return {"min_world_m": None, "max_world_m": None,
                    "method": "unavailable", "reason": "unsupported primitive and no rbound"}
    return {"min_world_m": (center - extent).tolist(),
            "max_world_m": (center + extent).tolist(), "method": method}


def _geometry_snapshot(env: Any) -> dict[str, Any]:
    sim = env._base_env().sim
    model, data = sim.model, sim.data
    cup_root = "red_coffee_mug_1"
    tray_root = "wooden_tray_1"
    roots = {}
    for name in (cup_root, tray_root):
        try:
            position = env._position(name)
            raw_quat = env._raw_obs.get(name + "_quat")
            roots[name] = {"position_world_m": position,
                           "quaternion_raw_observation": _finite_list(raw_quat)}
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            roots[name] = {"position_world_m": None, "quaternion_raw_observation": None}

    sites = []
    try:
        for site_id in range(int(model.nsite)):
            name = model.site_id2name(site_id) or ""
            if name.startswith((cup_root, tray_root)):
                sites.append({"name": name,
                              "position_world_m": _finite_list(data.site_xpos[site_id]),
                              "rotation_world_from_site": _finite_list(
                                  data.site_xmat[site_id].reshape(-1))})
        sites_available = True
    except (AttributeError, IndexError, TypeError, ValueError):
        sites_available = False

    geoms = []
    for geom_id in range(int(getattr(model, "ngeom", 0))):
        try:
            name = model.geom_id2name(geom_id) or ""
            if not name.startswith((cup_root, tray_root)):
                continue
            contype = int(model.geom_contype[geom_id])
            conaffinity = int(model.geom_conaffinity[geom_id])
            if contype == 0 and conaffinity == 0:
                continue
            position = _finite_list(data.geom_xpos[geom_id])
            rotation = _finite_list(data.geom_xmat[geom_id].reshape(-1))
            size = _finite_list(model.geom_size[geom_id])
            geom_type = int(model.geom_type[geom_id])
            geoms.append({"name": name, "type_id": geom_type,
                          "position_world_m": position,
                          "rotation_world_from_geom": rotation,
                          "size": size, "collision_type": contype,
                          "collision_affinity": conaffinity,
                          "aabb": _aabb_for_geom(model, data, geom_id, geom_type,
                                                  position, rotation, size)
                          if position is not None and rotation is not None and size is not None else
                          {"min_world_m": None, "max_world_m": None,
                           "method": "unavailable", "reason": "pose or size unavailable"}})
        except (AttributeError, IndexError, TypeError, ValueError):
            continue

    contacts = []
    try:
        for contact in data.contact[:int(data.ncon)]:
            name1 = model.geom_id2name(int(contact.geom1)) or ""
            name2 = model.geom_id2name(int(contact.geom2)) or ""
            if any(name.startswith(prefix) for name in (name1, name2)
                   for prefix in (cup_root, tray_root, "gripper0_")):
                try:
                    distance = float(contact.dist)
                except (AttributeError, TypeError, ValueError):
                    distance = None
                contacts.append({"geom_names": [name1, name2], "distance_m": distance})
        contacts_available = True
    except (AttributeError, TypeError, ValueError):
        contacts_available = False

    raw_qpos = env._raw_obs.get("robot0_eef_pos")
    return {"physical_step": int(env.steps), "robot_joints": _robot_joints(env._base_env(), sim),
            "object_roots": roots, "sites_available": sites_available, "sites": sites,
            "collision_geometries": geoms, "contacts_available": contacts_available,
            "contacts": contacts,
            "eef_position_world_m": _finite_list(raw_qpos),
            "cup_held_evaluator_only": bool(env._is_held())}


def inspect_endpoint(qualification_dir: str, output_dir: str) -> dict[str, Any]:
    """Replay a failed evaluator-only teacher endpoint and capture collision geometry."""
    import numpy as np
    import imageio.v3 as imageio
    from sep.cup_env import CupToTrayEnv
    from sep.correction_pilot import post_fault_prefix
    from sep.cup_env import task_spec as make_task_spec
    from experiments.robot.libero.libero_utils import quat2axisangle
    qualification_root = Path(qualification_dir)
    report_path = qualification_root / "report.json"
    actions_path = qualification_root / "teacher-actions.jsonl"
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    if report.get("teacher_state_access") != "evaluator_only":
        raise ValueError("endpoint geometry diagnostic requires an evaluator-only teacher")
    if report.get("source_initial_proprio_matches") is not True:
        raise ValueError("qualification initial proprio hash must match")
    fault = report.get("source_fault")
    if (not isinstance(fault, dict) or fault.get("fault_valid") is not True or
            fault.get("teleport") is not False or fault.get("held_before") is not True or
            fault.get("held_after") is not False):
        raise ValueError("source fault must be physically valid and non-teleporting")
    if report.get("no_reset_at_takeover") is not True or report.get("no_new_fault_at_takeover") is not True:
        raise ValueError("qualification must continue from the source slip without reset or new fault")
    if not actions_path.is_file():
        raise ValueError("qualification is missing teacher-actions.jsonl")
    actions_bytes = actions_path.read_bytes()
    teacher_actions = [json.loads(line) for line in actions_bytes.splitlines() if line.strip()]
    if report.get("teacher_action_count") != len(teacher_actions) or not teacher_actions:
        raise ValueError("qualification teacher action count mismatch")

    pilot_path = Path(report["source_pilot"])
    if not pilot_path.is_absolute():
        pilot_path = qualification_root / pilot_path
    pilot_report_path = pilot_path / "report.json"
    pilot_report = json.loads(pilot_report_path.read_text(encoding="utf-8"))
    episodes = [item for item in pilot_report.get("episodes", [])
                if item.get("mode") == "worker_only" and item.get("family") == "train" and
                item.get("condition") == "recoverable_slip"]
    if len(episodes) != 1:
        raise ValueError("source pilot must have exactly one training worker slip episode")
    episode = episodes[0]
    trace_path = Path(episode["trace_path"])
    if not trace_path.is_absolute():
        trace_path = pilot_path / trace_path
    trace_bytes = trace_path.read_bytes()
    trace_hash = hashlib.sha256(trace_bytes).hexdigest()
    if report.get("source_trace_sha256") != trace_hash:
        raise ValueError("source trace does not match the qualification trace hash")
    trace = [json.loads(line) for line in trace_bytes.splitlines() if line.strip()]
    prefix, parsed_fault = post_fault_prefix(trace)
    if parsed_fault != fault or len(prefix) != fault.get("step"):
        raise ValueError("qualification fault does not match the validated source trace prefix")
    for index, row in enumerate(teacher_actions):
        action = row.get("action")
        if (row.get("step") != len(prefix) + index or row.get("action_source") != "expert" or
                not isinstance(action, list) or len(action) != 7 or
                any(not math.isfinite(float(value)) or abs(float(value)) > 1.000001 for value in action)):
            raise ValueError("teacher actions must be contiguous, expert-sourced OSC vectors")
    expected_endpoint = len(prefix) + len(teacher_actions)
    expected_report_steps = report.get("result", {}).get("steps")
    if expected_report_steps != expected_endpoint:
        raise ValueError("teacher action endpoint does not match failed qualification step count")

    camera_model = episode.get("camera_model", pilot_report.get("camera_model", "pan_both_v1"))
    family, scene_seed = "train", int(episode["seed"])
    registered_spec = make_task_spec(family, scene_seed, "recoverable_slip", camera_model=camera_model)
    env = CupToTrayEnv(family, scene_seed, "recoverable_slip", resolution=256,
                       camera_model=camera_model)
    endpoints: dict[str, dict] = {}
    observations: dict[str, dict] = {}
    try:
        if env.spec != registered_spec:
            raise ValueError("simulator task spec differs from the registered source family/seed/camera")
        obs = env.reset(seed=scene_seed, condition="recoverable_slip")
        env._rollout_max_steps = 500
        initial_hash = None
        for source_event in prefix:
            action = source_event.get("executed_action")
            if not isinstance(action, list) or len(action) != 7:
                raise ValueError("source prefix contains malformed physical action")
            obs, *_ = env.step(action)
            if env.steps == 30:
                env._initial_cup_z = float(env._position("red_coffee_mug_1")[2])
                proprio = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                          obs["robot0_gripper_qpos"]]).astype(float).tolist()
                initial_hash = hashlib.sha256(json.dumps(
                    proprio, separators=(",", ":")).encode("utf-8")).hexdigest()
        if initial_hash != episode.get("initial_actor_proprio_sha256"):
            raise ValueError("replayed initial actor proprio hash mismatch")
        if env.steps != len(prefix) or env._is_held():
            raise ValueError("source prefix did not reproduce the physical dropped-cup state")
        endpoints["source_post_fault"] = _geometry_snapshot(env)
        observations["source_post_fault"] = env._actor_observation()
        for action_row in teacher_actions:
            if env.steps >= 500:
                raise ValueError("teacher replay exceeds the absolute 500-step cap")
            obs, *_ = env.step(action_row["action"])
        if env.steps != expected_endpoint:
            raise ValueError("replayed teacher endpoint step differs from expected source step")
        endpoints["teacher_endpoint"] = _geometry_snapshot(env)
        observations["teacher_endpoint"] = env._actor_observation()
    finally:
        env.close()

    output_root = Path(os.path.abspath(output_dir))
    output_root.mkdir(parents=True, exist_ok=True)
    camera_paths = {}
    for label, obs in observations.items():
        camera_paths[label] = {}
        for field, suffix in (("agentview_image", "external"),
                              ("robot0_eye_in_hand_image", "wrist")):
            path = output_root / f"{label}-{suffix}.png"
            imageio.imwrite(path, np.asarray(obs[field]))
            camera_paths[label][suffix] = str(path)
    result = {"kind": "cup_failed_teacher_physics_endpoint_diagnostic",
              "qualification_dir": str(qualification_root),
              "source_pilot": str(pilot_path), "source_episode_id": episode.get("episode_id"),
              "source_trace_sha256": trace_hash,
              "qualification_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
              "teacher_actions_sha256": hashlib.sha256(actions_bytes).hexdigest(),
              "source_fault": fault, "source_initial_proprio_matches": True,
              "source_prefix_steps": len(prefix), "teacher_action_count": len(teacher_actions),
              "total_physical_steps": expected_endpoint,
              "source_camera_model": camera_model,
              "task_spec": registered_spec,
              "snapshots": endpoints, "camera_pngs": camera_paths,
              "training_targets_created": False,
              "limits": ["Replay-only geometry/contact inspection; no policy or training data",
                         "Mesh bounds use compiled vertices when available, otherwise explicitly marked rbound sphere approximation",
                         "Measured geometry does not establish which contact caused task failure"]}
    (output_root / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


__all__ = ["inspect_endpoint"]
