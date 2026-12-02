"""LIBERO-backed cup-to-tray environment and deterministic scripted oracle.

The task uses LIBERO's existing ``red_coffee_mug`` and ``wooden_tray`` assets.
No object is teleported during an oracle rollout. Actions are normalized OSC
commands in [-1, 1]; translation scale is read from the live OSC controller's
output range (with LIBERO's 5 cm default as a guarded fallback).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable


FAMILY_LAYOUTS = {
    "train": {"cup_xy": (-0.10, -0.15), "tray_xy": (0.00, 0.26), "camera_yaw_deg": 0.0},
    "dev": {"cup_xy": (0.10, -0.15), "tray_xy": (-0.05, 0.26), "camera_yaw_deg": 12.0},
    "test": {"cup_xy": (-0.10, -0.10), "tray_xy": (0.10, 0.25), "camera_yaw_deg": -12.0},
}
CONDITIONS = ("clean", "recoverable_slip", "ambiguous")
TASK_LANGUAGE = "Pick up the red coffee mug and place it on the wooden tray."
CAMERA_MODELS = ("pan_both_v1", "orbit_external_v2")


def task_spec(family: str, scene_seed: int, condition: str,
              camera_model: str = "pan_both_v1") -> dict[str, Any]:
    if family not in FAMILY_LAYOUTS:
        raise ValueError(f"family must be one of {tuple(FAMILY_LAYOUTS)}")
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if camera_model not in CAMERA_MODELS:
        raise ValueError(f"camera_model must be one of {CAMERA_MODELS}")
    if type(scene_seed) is not int or scene_seed < 0:
        raise ValueError("scene_seed must be a nonnegative integer")
    layout = FAMILY_LAYOUTS[family]
    cup_xy = list(layout["cup_xy"])
    # Broaden the development training set to both sides of the workspace;
    # held-out layouts retain their separate tray positions and camera poses.
    if family == "train" and scene_seed % 2:
        cup_xy[0] = abs(cup_xy[0])
    return {"family": family, "split": family, "scene_seed": scene_seed,
            "condition": condition, "camera_model": camera_model, "cup_xy_m": cup_xy,
            "tray_xy_m": list(layout["tray_xy"]),
            "camera_yaw_deg": layout["camera_yaw_deg"],
            "task_language": TASK_LANGUAGE,
            "objects": {"target": "red_coffee_mug", "receptacle": "wooden_tray"},
            "units": "meters", "geometry_source": "LIBERO pinned assets"}


def validate_task_spec(spec: dict[str, Any]) -> list[str]:
    problems = []
    if spec.get("family") not in FAMILY_LAYOUTS or spec.get("split") != spec.get("family"):
        problems.append("family must map one-to-one to train/dev/test split")
    if spec.get("condition") not in CONDITIONS:
        problems.append("unknown experimental condition")
    if spec.get("camera_model", "pan_both_v1") not in CAMERA_MODELS:
        problems.append(f"camera_model must be one of {CAMERA_MODELS}")
    if spec.get("objects") != {"target": "red_coffee_mug", "receptacle": "wooden_tray"}:
        problems.append("task must use the registered mug and tray object assets")
    for key in ("cup_xy_m", "tray_xy_m"):
        value = spec.get(key)
        if not isinstance(value, list) or len(value) != 2 or not all(
                isinstance(x, (int, float)) and math.isfinite(float(x)) for x in value):
            problems.append(f"{key} must be a finite 2-D position in meters")
    if spec.get("units") != "meters":
        problems.append("all positional values must be in meters")
    yaw = spec.get("camera_yaw_deg")
    if not isinstance(yaw, (int, float)) or not math.isfinite(float(yaw)):
        problems.append("camera_yaw_deg must be finite")
    return problems


def layout_family_id(spec: dict[str, Any]) -> str:
    """Hash task layout with backward-compatible IDs for the legacy camera."""
    layout = {field: spec[field]
              for field in ["cup_xy_m", "tray_xy_m", "camera_yaw_deg", "objects"]}
    camera_model = spec.get("camera_model", "pan_both_v1")
    if camera_model != "pan_both_v1":
        layout["camera_model"] = camera_model
    return "cup-layout-" + hashlib.sha256(
        json.dumps(layout, sort_keys=True).encode()).hexdigest()[:16]


def task_bddl(spec: dict[str, Any]) -> str:
    errors = validate_task_spec(spec)
    if errors:
        raise ValueError("invalid cup task spec: " + "; ".join(errors))
    cx, cy = spec["cup_xy_m"]
    tx, ty = spec["tray_xy_m"]
    def range_region(name: str, x: float, y: float) -> str:
        return (f"      ({name}\n        (:target kitchen_table)\n"
                f"        (:ranges (({x - .012:.6f} {y - .012:.6f} {x + .012:.6f} {y + .012:.6f})))\n"
                "        (:yaw_rotation ((0 0))))\n")
    return f"""(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:domain robosuite)
  (:language {TASK_LANGUAGE})
  (:regions
{range_region('cup_start_region', cx, cy)}{range_region('tray_start_region', tx, ty)}
    (contain_region
      (:target wooden_tray_1)
    )
  )
  (:fixtures
    kitchen_table - kitchen_table
  )
  (:objects
    red_coffee_mug_1 - red_coffee_mug
    wooden_tray_1 - wooden_tray
  )
  (:obj_of_interest
    red_coffee_mug_1
    wooden_tray_1
  )
  (:init
    (On red_coffee_mug_1 kitchen_table_cup_start_region)
    (On wooden_tray_1 kitchen_table_tray_start_region)
  )
  (:goal
    (And (In red_coffee_mug_1 wooden_tray_1_contain_region))
  )
)
"""


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
            aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw)


class CupToTrayEnv:
    """Custom real-geometry LIBERO task with evaluator-only state and oracle.

    ``step`` returns a policy-facing observation without object poses. Ground
    truth remains private in ``_raw_obs`` and is used only by the scripted
    evaluator/oracle. ``oracle_rollout`` transitions carry images and proprio
    at the instant before each action; fault-open actions are tagged
    ``action_source='intervention'`` and must not be used as expert labels.
    """

    def __init__(self, family: str, scene_seed: int, condition: str,
                 resolution: int = 256, env_factory: Callable[..., Any] | None = None,
                 camera_model: str = "pan_both_v1"):
        self.spec = task_spec(family, scene_seed, condition, camera_model=camera_model)
        if type(resolution) is not int or resolution < 16:
            raise ValueError("resolution must be an integer >=16")
        self.resolution = resolution
        self._env_factory = env_factory
        self._tempdir: tempfile.TemporaryDirectory | None = None
        self.env = None
        self._raw_obs: dict[str, Any] | None = None
        self._camera_original: dict[str, tuple[Any, Any]] = {}
        self._scale = (0.05, 0.05, 0.05)
        self._occlusion_active = False
        self._done = False
        self._pending_checkpoint_decision: str | None = None
        self.steps = 0
        self._rollout_max_steps = 500
        self._initial_cup_z: float | None = None

    @staticmethod
    def _configure_libero() -> Path:
        import yaml
        import importlib
        root = Path(importlib.import_module("libero.libero").__file__).resolve().parent
        config_path = Path(os.environ.get("LIBERO_CONFIG_PATH", "/tmp/libero-config"))
        config_path.mkdir(parents=True, exist_ok=True)
        paths = {"benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
                 "init_states": str(root / "init_files"), "assets": str(root / "assets"),
                 "datasets": "/tmp/libero-datasets"}
        Path(paths["datasets"]).mkdir(parents=True, exist_ok=True)
        (config_path / "config.yaml").write_text(yaml.safe_dump(paths), encoding="utf-8")
        os.environ["LIBERO_CONFIG_PATH"] = str(config_path)
        return root

    def _create_env(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory(prefix="sep-cup-task-")
        bddl_path = Path(self._tempdir.name) / "cup_to_tray.bddl"
        bddl_path.write_text(task_bddl(self.spec), encoding="utf-8")
        if self._env_factory is None:
            self._configure_libero()
            from libero.libero.envs import OffScreenRenderEnv
            self.env = OffScreenRenderEnv(bddl_file_name=str(bddl_path),
                                          camera_heights=self.resolution,
                                          camera_widths=self.resolution,
                                          horizon=700)
        else:
            self.env = self._env_factory(str(bddl_path), self.resolution)
        self._read_controller_scale()

    def _base_env(self):
        return getattr(self.env, "env", self.env)

    def _read_controller_scale(self) -> None:
        try:
            controller = self._base_env().robots[0].controller
            maxima = getattr(controller, "output_max")
            minima = getattr(controller, "output_min")
            values = tuple(max(abs(float(minima[i])), abs(float(maxima[i]))) for i in range(3))
            if all(math.isfinite(x) and x > 0 for x in values):
                self._scale = values
        except (AttributeError, IndexError, TypeError, ValueError):
            # robosuite's default OSC_POSE translational output range is ±0.05 m.
            self._scale = (0.05, 0.05, 0.05)

    def _set_camera_yaw(self) -> None:
        sim = self._base_env().sim
        yaw = math.radians(float(self.spec["camera_yaw_deg"]))
        yaw_q = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        if self.spec.get("camera_model", "pan_both_v1") == "pan_both_v1":
            for name in ("agentview", "robot0_eye_in_hand"):
                try:
                    camera_id = sim.model.camera_name2id(name)
                    if name not in self._camera_original:
                        self._camera_original[name] = (sim.model.cam_pos[camera_id].copy(),
                                                       sim.model.cam_quat[camera_id].copy())
                    original_pos, original_quat = self._camera_original[name]
                    sim.model.cam_pos[camera_id] = original_pos
                    sim.model.cam_quat[camera_id] = _quat_mul(yaw_q, original_quat)
                except (AttributeError, KeyError, ValueError, IndexError):
                    continue
        else:
            try:
                import numpy as np
                from scipy.spatial.transform import Rotation

                camera_id = sim.model.camera_name2id("agentview")
                if "agentview" not in self._camera_original:
                    self._camera_original["agentview"] = (
                        sim.model.cam_pos[camera_id].copy(), sim.model.cam_quat[camera_id].copy())
                local_pos, local_quat_wxyz = self._camera_original["agentview"]
                parent_id = int(sim.model.cam_bodyid[camera_id])
                parent_pos = np.asarray(sim.data.body_xpos[parent_id], dtype=float)
                parent_matrix = np.asarray(sim.data.body_xmat[parent_id], dtype=float).reshape(3, 3)
                parent_rotation = Rotation.from_matrix(parent_matrix)
                local_rotation = Rotation.from_quat([local_quat_wxyz[1], local_quat_wxyz[2],
                                                      local_quat_wxyz[3], local_quat_wxyz[0]])
                if yaw == 0.0:
                    sim.model.cam_pos[camera_id] = local_pos
                    sim.model.cam_quat[camera_id] = local_quat_wxyz
                    sim.forward()
                    return
                world_position = parent_pos + parent_rotation.apply(np.asarray(local_pos, dtype=float))
                world_yaw = Rotation.from_euler("z", yaw)
                rotated_world_position = world_yaw.apply(world_position)
                rotated_local_position = parent_rotation.inv().apply(rotated_world_position - parent_pos)
                # Express the world-Z orbit in parent coordinates, then apply
                # it to the original local camera orientation.
                parent_local_yaw = parent_rotation.inv() * world_yaw * parent_rotation
                rotated_local_rotation = parent_local_yaw * local_rotation
                xyzw = rotated_local_rotation.as_quat()
                sim.model.cam_pos[camera_id] = rotated_local_position
                sim.model.cam_quat[camera_id] = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]
            except (AttributeError, KeyError, ValueError, IndexError) as exc:
                raise RuntimeError("Cannot apply the explicit orbital camera configuration") from exc
        sim.forward()

    def _camera_calibration(self) -> dict[str, Any]:
        result = {"units": "meters", "world_frame": "MuJoCo world",
                  "camera_model": self.spec.get("camera_model", "pan_both_v1"), "cameras": {}}
        sim = self._base_env().sim
        for name in ("agentview", "robot0_eye_in_hand"):
            try:
                index = sim.model.camera_name2id(name)
                result["cameras"][name] = {
                    "position_world_m": [float(v) for v in sim.data.cam_xpos[index]],
                    "rotation_world_from_camera": [float(v) for v in sim.data.cam_xmat[index].reshape(-1)],
                }
            except (AttributeError, KeyError, ValueError, IndexError):
                result["cameras"][name] = None
        try:
            result["robot_base_position_world_m"] = [float(v) for v in self._base_env().robots[0].base_pos]
        except (AttributeError, TypeError):
            result["robot_base_position_world_m"] = None
        return result

    def reset(self, seed: int | None = None, condition: str | None = None) -> dict[str, Any]:
        if condition is not None:
            if condition not in CONDITIONS:
                raise ValueError(f"condition must be one of {CONDITIONS}")
            self.spec["condition"] = condition
        if seed is not None:
            self.spec["scene_seed"] = int(seed)
        if self.env is None:
            self._create_env()
        self._occlusion_active = False
        self.steps = 0
        self._done = False
        self._pending_checkpoint_decision = None
        self.env.seed(self.spec["scene_seed"])
        self._raw_obs = self.env.reset()
        self._desired_eef_rotation = None
        self._set_camera_yaw()
        # Refresh images after modifying the model's camera orientation.
        try:
            self._raw_obs = self._base_env()._get_observations(force_update=True)
        except (AttributeError, TypeError):
            pass
        cup = self._position("red_coffee_mug_1")
        self._initial_cup_z = cup[2]
        return self._actor_observation()

    def _position(self, obj: str) -> list[float]:
        if self._raw_obs is None:
            raise RuntimeError("reset must be called first")
        key = obj + "_pos"
        if key in self._raw_obs:
            return [float(x) for x in self._raw_obs[key]]
        model = self._base_env().sim.model
        body_id = model.body_name2id(obj)
        return [float(x) for x in self._base_env().sim.data.body_xpos[body_id]]

    def _actor_observation(self) -> dict[str, Any]:
        if self._raw_obs is None:
            raise RuntimeError("reset must be called first")
        result = {}
        for key in ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
                    "robot0_eef_quat", "robot0_gripper_qpos"):
            if key in self._raw_obs:
                value = self._raw_obs[key]
                result[key] = value.copy() if hasattr(value, "copy") else value
        if self._occlusion_active:
            for key in ("agentview_image", "robot0_eye_in_hand_image"):
                if key in result:
                    result[key][...] = 0
        return result

    def step(self, action):
        if self.env is None or self._raw_obs is None:
            raise RuntimeError("reset must be called first")
        if len(action) != 7 or not all(math.isfinite(float(x)) for x in action):
            raise ValueError("action must be a finite 7-vector")
        import numpy as np
        vector = np.asarray(action, dtype=float)
        if np.any(np.abs(vector) > 1.000001):
            raise ValueError("OSC action coordinates must be normalized to [-1, 1]")
        if self.steps >= self._rollout_max_steps:
            raise RuntimeError(f"rollout step limit ({self._rollout_max_steps}) reached")
        self._raw_obs, reward, self._done, info = self.env.step(vector.tolist())
        self.steps += 1
        return self._actor_observation(), float(reward), bool(self._done), {"evaluator_access": "evaluator_only"}

    def _transition(self, action: list[float], phase: str, source: str = "expert",
                    checkpoint_decision: str | None = None,
                    transitions: list[dict[str, Any]] | None = None,
                    callback: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        actor_obs = self._actor_observation()
        occluded = self._occlusion_active
        if checkpoint_decision is None and self._pending_checkpoint_decision is not None:
            checkpoint_decision = self._pending_checkpoint_decision
            self._pending_checkpoint_decision = None
        row = {"step": self.steps, "obs": actor_obs, "action": list(action),
               "action_source": source, "phase": phase,
               "camera_calibration_evaluator_only": self._camera_calibration(),
               "occlusion_evaluator_only": occluded}
        if checkpoint_decision:
            row["checkpoint_decision_evaluator_only"] = checkpoint_decision
            row["checkpoint_label_access"] = "evaluator_only"
        if transitions is not None:
            transitions.append(row)
        if callback is not None:
            callback(row)
        self.step(action)
        return row

    def _orientation_command(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        if self._desired_eef_rotation is None:
            return [0., 0., 0.]
        current = Rotation.from_quat(self._raw_obs["robot0_eef_quat"]).as_matrix()
        delta = Rotation.from_matrix(self._desired_eef_rotation @ current.T).as_rotvec()
        controller = self._base_env().robots[0].controller
        scale = np.asarray(controller.output_max)[3:6]
        return np.clip(delta / scale, -.85, .85).tolist()

    def _move_to(self, target, phase: str, transitions, frames, callback,
                 *, grip: float, max_steps: int = 80, tolerance: float = 0.012,
                 source: str = "expert",
                 orientation_action: tuple[float, float, float] = (0., 0., 0.)) -> bool:
        for _ in range(max_steps):
            if self.steps >= self._rollout_max_steps:
                return False
            if self._done:
                return True
            eef = [float(x) for x in self._raw_obs["robot0_eef_pos"]]
            error = [float(target[i]) - eef[i] for i in range(3)]
            rotation = self._orientation_command() if self._desired_eef_rotation is not None else list(orientation_action)
            if math.sqrt(sum(x*x for x in error)) <= tolerance and max(abs(x) for x in rotation) < .08:
                return True
            # Normalized OSC input maps [-1,1] to controller.output_[min,max].
            action = ([max(-0.85, min(0.85, error[i] / self._scale[i])) for i in range(3)]
                      + rotation + [grip])
            self._transition(action, phase, source, transitions=transitions, callback=callback)
            frames.append(self._actor_observation()["agentview_image"])
        return False

    def _hold(self, grip: float, n: int, phase: str, transitions, frames, callback,
              source: str = "expert",
              orientation_action: tuple[float, float, float] = (0., 0., 0.)) -> None:
        for _ in range(n):
            if self.steps >= self._rollout_max_steps:
                break
            rotation = self._orientation_command() if self._desired_eef_rotation is not None else list(orientation_action)
            action = [0., 0., 0., *rotation, grip]
            self._transition(action, phase, source, transitions=transitions, callback=callback)
            frames.append(self._actor_observation()["agentview_image"])

    def _is_held(self) -> bool:
        cup, eef = self._position("red_coffee_mug_1"), [float(x) for x in self._raw_obs["robot0_eef_pos"]]
        return bool(self._initial_cup_z is not None and cup[2] >= self._initial_cup_z + 0.025
                    and math.dist(cup, eef) < 0.16)

    def _pickup(self, transitions, frames, callback, *, grasp_height_offset: float = 0.01,
                grasp_xy_offset: tuple[float, float] = (-0.015, 0.),
                wrist_yaw_command: float = 0., grasp_tolerance: float = 0.055) -> bool:
        cup = self._position("red_coffee_mug_1")
        from scipy.spatial.transform import Rotation
        if self._desired_eef_rotation is None:
            initial = Rotation.from_quat(self._raw_obs["robot0_eef_quat"])
            self._desired_eef_rotation = (Rotation.from_rotvec([0., 0., math.pi / 2]) * initial).as_matrix()
        sim = self._base_env().sim
        model = sim.model
        main_geom = next((i for i in range(model.ngeom)
                          if model.geom_id2name(i) == "red_coffee_mug_1_g0"), None)
        # LIBERO's mug root is offset from its actual body mesh center; the
        # mesh may also have a task-specific orientation. Target the live mesh
        # center so the fingers close across the ceramic body, not empty space.
        center = ([float(v) for v in sim.data.geom_xpos[main_geom]]
                  if main_geom is not None else [cup[0], cup[1], cup[2] + 0.065])
        # Put the palm just above the rim so the fingers can flank the upper
        # wall without forcing the tool center through the mug's solid mesh.
        grasp = [center[0] + grasp_xy_offset[0], center[1] + grasp_xy_offset[1],
                 center[2] + grasp_height_offset]
        above = [grasp[0], grasp[1], grasp[2] + 0.16]
        orientation = (0., 0., wrist_yaw_command)
        if not self._move_to(above, "approach", transitions, frames, callback,
                             grip=-1., orientation_action=orientation):
            return False
        if not self._move_to(grasp, "grasp_position", transitions, frames, callback,
                             grip=-1., orientation_action=orientation,
                             tolerance=grasp_tolerance):
            # An open finger may contact the rim before the tool reaches the
            # nominal center. Close only if the live tool is near that target;
            # held-object evidence after lifting remains the acceptance test.
            current = [float(x) for x in self._raw_obs["robot0_eef_pos"]]
            if math.dist(current, grasp) > .06:
                return False
        for _ in range(16):
            if self.steps >= self._rollout_max_steps:
                return False
            current = self._raw_obs["robot0_eef_pos"]
            correction = [max(-.3, min(.3, (grasp[i] - float(current[i])) / self._scale[i])) for i in range(3)]
            self._transition(correction + self._orientation_command() + [1.], "grasp_close",
                             transitions=transitions, callback=callback)
            frames.append(self._actor_observation()["agentview_image"])
        lift = [grasp[0], grasp[1], grasp[2] + 0.22]
        if not self._move_to(lift, "lift", transitions, frames, callback,
                             grip=+1., orientation_action=orientation):
            return False
        self._hold(+1., 8, "lift_settle", transitions, frames, callback,
                   orientation_action=orientation)
        return self._is_held()

    def oracle_rollout(self, max_steps: int = 500,
                       callback: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        if max_steps < 1 or max_steps > 500:
            raise ValueError("max_steps must be in [1, 500]")
        self.reset(self.spec["scene_seed"])
        self._rollout_max_steps = max_steps
        transitions: list[dict[str, Any]] = []
        frames = [self._actor_observation()["agentview_image"]]
        events: list[dict[str, Any]] = []
        condition = self.spec["condition"]
        recovered = False
        pending_decision = None
        attempt = 0
        # Let the reset settle before measuring the cup's baseline height.
        self._hold(-1., 30, "initial_settle", transitions, frames, callback)
        self._initial_cup_z = self._position("red_coffee_mug_1")[2]
        while self.steps < max_steps and attempt < 3 and not self._done:
            attempt += 1
            # Bounded alternate approaches avoid repeatedly driving an open
            # finger into the rim. Every candidate is still accepted only
            # after an actual grasp and lift; no simulator state is changed.
            side = .015 if self._position("red_coffee_mug_1")[0] > 0 else -.015
            height, offset = ((.01, (side, 0.)) if attempt == 1 else
                              (-.01, (-side, 0.)) if attempt == 2 else
                              (.03, (side, 0.)))
            held = self._pickup(transitions, frames, callback,
                                grasp_height_offset=height, grasp_xy_offset=offset)
            if self.steps >= max_steps:
                break
            if not held:
                events.append({"type": "grasp_failed", "attempt": attempt,
                               "evaluator_access": "evaluator_only"})
                self._hold(-1., 10, "failed_grasp_open", transitions, frames, callback)
                continue
            if condition == "recoverable_slip" and not recovered:
                events.append({"type": "pre_fault_state", "held": True,
                               "evaluator_access": "evaluator_only"})
                # A real gripper-opening intervention drops the mug; no state reset/teleport.
                for _ in range(6):
                    if self.steps >= max_steps:
                        break
                    action = [0., 0., 0., 0., 0., 0., -1.]
                    self._transition(action, "recoverable_slip_open", "intervention",
                                     transitions=transitions, callback=callback)
                    frames.append(self._actor_observation()["agentview_image"])
                self._hold(-1., 8, "slip_settle", transitions, frames, callback,
                           source="intervention")
                held_after_slip = self._is_held()
                if held_after_slip:
                    events.append({"type": "slip_failure", "held": True,
                                   "evaluator_access": "evaluator_only"})
                    break
                events.append({"type": "checkpoint", "decision": "REVISE", "held": False,
                               "evaluator_access": "evaluator_only"})
                pending_decision = "REVISE"
                self._pending_checkpoint_decision = "REVISE"
                recovered = True
                continue
            if condition == "ambiguous" and attempt == 1:
                # Mask the checkpoint observation only; approach stays visible.
                events.append({"type": "checkpoint", "decision": "VERIFY", "held": self._is_held(),
                               "occlusion": "checkpoint_frame_black_mask", "evaluator_access": "evaluator_only"})
                pending_decision = "VERIFY"
                self._occlusion_active = True
                self._transition([0., 0., 0., 0., 0., 0., +1.], "verify_fresh_observation",
                                 transitions=transitions, callback=callback,
                                 checkpoint_decision=pending_decision)
                frames.append(self._actor_observation()["agentview_image"])
                self._occlusion_active = False
                self._transition([0., 0., 0., 0., 0., 0., +1.], "verify_after_clear",
                                 transitions=transitions, callback=callback,
                                 checkpoint_decision="ACCEPT")
                frames.append(self._actor_observation()["agentview_image"])
                if not self._is_held():
                    events.append({"type": "verification_failed", "evaluator_access": "evaluator_only"})
                    break
                events.append({"type": "checkpoint", "decision": "ACCEPT", "held": True,
                               "fresh_observation": True, "evaluator_access": "evaluator_only"})
                pending_decision = "ACCEPT"
            else:
                events.append({"type": "checkpoint", "decision": "ACCEPT", "held": self._is_held(),
                               "evaluator_access": "evaluator_only"})
                pending_decision = "ACCEPT"
            if pending_decision:
                # Mark the next current observation/action, never a future outcome.
                self._transition([0., 0., 0., 0., 0., 0., +1.], "checkpoint_release",
                                 transitions=transitions, callback=callback,
                                 checkpoint_decision=pending_decision)
                frames.append(self._actor_observation()["agentview_image"])
                pending_decision = None
            tray = self._position("wooden_tray_1")
            # Mug bottom_site is 6 cm below its body root; tray floor is near
            # the tray root. Preserve the same 18 cm EEF-to-mug grasp offset.
            carry = [tray[0], tray[1], tray[2] + 0.48]
            place = [tray[0], tray[1], tray[2] + 0.30]
            self._move_to(carry, "transport", transitions, frames, callback, grip=+1.)
            self._move_to(place, "place_position", transitions, frames, callback, grip=+1.)
            self._hold(-1., 18, "release_and_settle", transitions, frames, callback)
            if self._done or bool(self._base_env()._check_success()):
                self._done = True
                break
            # Recovery attempt after a missed placement is physical: close, lift,
            # align, and place again from the measured mug position.
            events.append({"type": "placement_retry", "attempt": attempt,
                           "evaluator_access": "evaluator_only"})
            self._occlusion_active = False

        success = bool(self._done or self._base_env()._check_success())
        result = {"success": success, "recovered": bool(recovered and success),
                  "steps": self.steps, "frames": frames, "transitions": transitions,
                  "events": events, "condition": condition, "family": self.spec["family"],
                  "scene_seed": self.spec["scene_seed"], "task_language": TASK_LANGUAGE,
                  "task_spec": dict(self.spec), "camera_calibration": self._camera_calibration(),
                  "controller_translation_scale_m": list(self._scale),
                  "success_source": "LIBERO simulator BDDL goal predicate"}
        return result

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
        if self._tempdir is not None:
            self._tempdir.cleanup()
            self._tempdir = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


__all__ = ["CONDITIONS", "FAMILY_LAYOUTS", "TASK_LANGUAGE", "CupToTrayEnv",
           "task_spec", "task_bddl", "validate_task_spec"]
