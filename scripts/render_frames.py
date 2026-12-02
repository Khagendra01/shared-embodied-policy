"""Render a real camera-frame transfer dataset on Modal's pinned simulator image.

Run ``modal run scripts/render_frames.py --scenes 60``. Only the small
manifest/report is downloaded locally; rendered RGB frames and JSONL records
are stored on the ``sep-data`` Modal Volume.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import uuid
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sep.rendered_frames import (camera_intrinsics, project_world_point,
                                 validate_rendered_records)  # noqa: E402
if modal.is_local():
    # Reuse the audited, pinned LIBERO/robosuite/MuJoCo image recipe on the
    # host only. Container imports get the already-built function image.
    from scripts.sim_smoke import load_lock, simulator_image  # noqa: E402
    lock = load_lock()
    image = simulator_image(lock).pip_install("imageio-ffmpeg==0.4.9").add_local_python_source("sep")
else:
    lock = None
    image = None

app = modal.App("shared-embodied-policy-rendered-frames")
volume = modal.Volume.from_name("sep-data", create_if_missing=True)


def _camera_quaternion(yaw: float, elevation: float) -> tuple[float, float, float, float]:
    """Quaternion (w,x,y,z) for camera local right/up/backward axes."""
    # Rotation matrix columns: camera-right, camera-up, and camera-back.
    right = (-math.sin(yaw), math.cos(yaw), 0.0)
    up = (-math.sin(elevation) * math.cos(yaw),
          -math.sin(elevation) * math.sin(yaw), math.cos(elevation))
    back = (math.cos(elevation) * math.cos(yaw),
            math.cos(elevation) * math.sin(yaw), math.sin(elevation))
    m00, m10, m20 = right
    m01, m11, m21 = up
    m02, m12, m22 = back
    trace = m00 + m11 + m22
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        return (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    if m00 > m11 and m00 > m22:
        s = math.sqrt(1 + m00 - m11 - m22) * 2
        return ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    if m11 > m22:
        s = math.sqrt(1 + m11 - m00 - m22) * 2
        return ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    s = math.sqrt(1 + m22 - m00 - m11) * 2
    return ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)


@app.function(image=image, gpu="T4", timeout=600, retries=0, max_containers=1,
              volumes={"/results": volume})
def render_dataset(seed: int, scenes: int, width: int, height: int, provenance_lock: dict) -> dict:
    import hashlib
    import platform
    import subprocess
    import numpy as np
    import imageio.v3 as iio
    import mujoco
    from importlib.metadata import version

    if scenes < 6 or scenes > 300:
        raise ValueError("scenes must be between 6 and 300")
    rng = random.Random(seed)
    families = [f"tabletop-{i:02d}" for i in range(6)]
    split_for_family = {fam: ("discovery" if i < 2 else "dev" if i < 4 else "test")
                        for i, fam in enumerate(families)}
    # The two test scene families also receive the isolated rear-oblique view.
    # Other splits use front-oblique views, making viewpoint generalization
    # separately inspectable and keeping the withheld family out of training.
    colors = [(.22, .37, .61), (.67, .31, .22), (.32, .57, .35),
              (.61, .51, .23), (.39, .34, .59), (.21, .54, .56)]
    root = Path("/results") / ("rendered-frames-" + uuid.uuid4().hex[:12])
    image_root = root / "images"
    image_root.mkdir(parents=True)
    records = []
    calibration_by_scene = {}
    frame_hashes = []
    rendered = 0
    fovy = 50.0
    center = (0.0, 0.0)
    radius = .95
    elevation = math.radians(34)

    def make_model(family_index: int, yaw: float):
        table_rgba = " ".join(map(str, (*colors[family_index], 1)))
        # The cup is a fixed, hollow-looking cup-shaped visual marker. The
        # gripper is a three-finger marker. Both are independent mocap bodies,
        # so frame interventions alter exactly the specified world variable.
        xml = f'''<mujoco model="rendered_frame_{family_index}">
          <compiler angle="radian"/><option timestep="0.01" gravity="0 0 -9.81"/>
          <visual><global offwidth="{width}" offheight="{height}"/><quality shadowsize="1024"/></visual>
          <worldbody>
            <light pos="0 -1 2.5" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
            <geom name="table" type="box" pos="0 0 .72" size=".48 .40 .035" rgba="{table_rgba}"/>
            <geom name="base" type="cylinder" pos="-.38 -.29 .775" size=".075 .018" rgba=".18 .18 .2 1"/>
            <body name="cup" mocap="true" pos=".15 .10 .775">
              <geom type="cylinder" pos="0 0 .045" size=".036 .045" rgba=".86 .17 .12 1"/>
              <geom type="cylinder" pos="0 0 .086" size=".027 .002" rgba=".22 .045 .035 1"/>
              <geom type="cylinder" pos="0 0 .007" size=".030 .003" rgba=".72 .11 .09 1"/>
            </body>
            <body name="eef" mocap="true" pos="0 0 .775">
              <!-- High-mounted yellow center marker stays visible above the jaw housing. -->
              <geom type="sphere" pos="0 0 .075" size=".017" rgba=".96 .72 .08 1"/>
              <geom type="box" pos="0 0 .042" size=".024 .024 .012" rgba=".17 .18 .20 1"/>
              <geom type="box" pos=".028 0 .03" size=".011 .006 .018" rgba=".17 .18 .20 1"/>
              <geom type="box" pos="-.028 0 .03" size=".011 .006 .018" rgba=".17 .18 .20 1"/>
            </body>
            <camera name="view" pos="{radius*math.cos(yaw):.8f} {radius*math.sin(yaw):.8f} {.775+radius*math.sin(elevation):.8f}"
              xyaxes="{-math.sin(yaw):.8f} {math.cos(yaw):.8f} 0 {-math.sin(elevation)*math.cos(yaw):.8f} {-math.sin(elevation)*math.sin(yaw):.8f} {math.cos(elevation):.8f}"
              fovy="{fovy}"/>
          </worldbody>
        </mujoco>'''
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        return model, data, model.camera("view").id, model.body("cup").mocapid[0], model.body("eef").mocapid[0]

    # Compile one model per scene family; camera extrinsics are changed in
    # MuJoCo itself for each captured frame.
    models = {}
    def render(frame_id: str, family_index: int, yaw: float,
               cup_xy: tuple[float, float], eef_xy: tuple[float, float]):
        nonlocal rendered
        key = (family_index, 0.0)
        if key not in models:
            models[key] = make_model(*key)
        model, data, camid, cup_mocap, eef_mocap = models[key]
        model.cam_pos[camid] = [radius * math.cos(yaw), radius * math.sin(yaw),
                                .775 + radius * math.sin(elevation)]
        model.cam_quat[camid] = _camera_quaternion(yaw, elevation)
        data.mocap_pos[cup_mocap] = [cup_xy[0], cup_xy[1], .775]
        data.mocap_pos[eef_mocap] = [eef_xy[0], eef_xy[1], .775]
        mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, height=height, width=width)
        renderer.update_scene(data, camera=camid)
        rgb = renderer.render()
        del renderer
        if rgb.shape != (height, width, 3) or int(rgb.std()) < 3:
            raise RuntimeError("MuJoCo RGB render is blank or has unexpected dimensions")
        path = image_root / f"{frame_id}.png"
        iio.imwrite(path, rgb)
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        frame_hashes.append(digest)
        rendered += 1
        # MuJoCo's camera pose is the authoritative emitted camera transform.
        campos = data.cam_xpos[camid].astype(float).tolist()
        camrot = data.cam_xmat[camid].reshape(3, 3).astype(float).tolist()
        intr = camera_intrinsics(width, height, fovy)
        return str(path.relative_to(root)), rgb, {
            "camera_position_world_m": [round(v, 8) for v in campos],
            "camera_rotation_world_from_camera": [[round(v, 8) for v in row] for row in camrot],
            "camera_yaw_rad": round(yaw, 8),
            "camera_intrinsics": intr,
            "camera_id": "view", "render_engine": f"MuJoCo {version('mujoco')}",
        }

    def marker_centroid(rgb, kind: str, expected_xy=None):
        # Locate the actual rendered marker pixels. Broad thresholds tolerate
        # MuJoCo lighting and shading while excluding the neutral tabletop.
        if kind == "eef":
            mask = (rgb[:, :, 0] > 30) & (rgb[:, :, 1] > 10) & \
                   (rgb[:, :, 0] > 1.15 * rgb[:, :, 1]) & \
                   (rgb[:, :, 0] < 1.6 * rgb[:, :, 1]) & \
                   (rgb[:, :, 1] > 1.25 * rgb[:, :, 2])
        else:
            mask = (rgb[:, :, 0] > 25) & (rgb[:, :, 0] > 1.35 * rgb[:, :, 1]) & \
                   (rgb[:, :, 0] > 1.2 * rgb[:, :, 2])
        if expected_xy is not None:
            yy_grid, xx_grid = np.ogrid[:height, :width]
            mask &= ((xx_grid - expected_xy[0]) ** 2 +
                     (yy_grid - expected_xy[1]) ** 2) <= 14.0 ** 2
        yy, xx = np.where(mask)
        if len(xx) < 5:
            raise RuntimeError(f"rendered {kind} marker color was not visible")
        return [float(xx.mean()), float(yy.mean())], int(len(xx))

    def make_row(scene_id, family, split, device, condition, pair_id, side, yaw,
                 target, eef, signs, record_type="imitation", pair_view_index=0):
        frame_id = f"{scene_id}-{condition}-{pair_id.rsplit('-', 1)[-1]}-{side}-{record_type}-{pair_view_index}"
        asset, rgb, camera = render(frame_id, families.index(family), yaw, target, eef)
        displacement = (target[0] - eef[0], target[1] - eef[1])
        command = {axis: round(displacement[i] * signs[axis], 6)
                   for i, axis in enumerate(("x", "y"))}
        eef_world = [eef[0], eef[1], .85]
        target_world = [target[0], target[1], .82]
        eef_pixel = project_world_point(eef_world, camera["camera_position_world_m"],
                                        camera["camera_rotation_world_from_camera"],
                                        camera["camera_intrinsics"])
        target_pixel = project_world_point(target_world, camera["camera_position_world_m"],
                                           camera["camera_rotation_world_from_camera"],
                                           camera["camera_intrinsics"])
        for pixel in (eef_pixel, target_pixel):
            if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
                raise RuntimeError(f"labeled object point projects outside rendered frame: {pixel}")
        eef_centroid, eef_pixels = marker_centroid(rgb, "eef", eef_pixel[:2])
        target_centroid, target_pixels = marker_centroid(rgb, "target", target_pixel[:2])
        # Compare against camera projection of the colored markers' geometric
        # centers; the tolerance covers finite marker extent and rasterization.
        centroid_errors = {
            "eef": math.dist(eef_centroid, eef_pixel[:2]),
            "target": math.dist(target_centroid, target_pixel[:2]),
        }
        if max(centroid_errors.values()) > 4.0:
            raise RuntimeError(f"pixel marker centroid disagrees with camera projection: {centroid_errors}; "
                               f"centroids={{'eef': {eef_centroid}, 'target': {target_centroid}}}; "
                               f"projected={{'eef': {eef_pixel[:2]}, 'target': {target_pixel[:2]}}}")
        actor = {"rgb_path": asset,
                 "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                 "calibration_observations": [],
                 "goal_language": "Move the cup to the marked goal."}
        # No mapping, target coordinates, or relation QA/caption is serialized
        # into the actor record. Evaluator coordinates stay in a sibling field.
        camera_right = [camera["camera_rotation_world_from_camera"][i][0] for i in range(3)]
        camera_up = [camera["camera_rotation_world_from_camera"][i][1] for i in range(3)]
        displacement3 = [displacement[0], displacement[1], 0.0]
        camera_displacement = [round(sum(displacement3[i] * axis[i] for i in range(3)), 8)
                               for axis in (camera_right, camera_up)]
        evaluator = {**camera,
            "eef_world_position_m": [round(eef[0], 6), round(eef[1], 6), .793],
            "target_world_position_m": [round(target[0], 6), round(target[1], 6), .82],
            "robot_base_position_world_m": [0.0, 0.0, .775],
            "robot_base_displacement_m": [round(displacement[0], 6), round(displacement[1], 6)],
            "required_robot_base_displacement_m": [round(displacement[0], 6), round(displacement[1], 6)],
            "relative_target_displacement_camera_xy_m": camera_displacement,
            "eef_marker_pixel_xy": [round(eef_pixel[0], 4), round(eef_pixel[1], 4)],
            "target_marker_pixel_xy": [round(target_pixel[0], 4), round(target_pixel[1], 4)],
            "relative_target_displacement_image_px": [round(target_pixel[i] - eef_pixel[i], 4)
                                                        for i in range(2)],
            "rendered_marker_centroids_px": {"eef": [round(x, 4) for x in eef_centroid],
                                               "target": [round(x, 4) for x in target_centroid]},
            "rendered_marker_pixel_counts": {"eef": eef_pixels, "target": target_pixels},
            "projection_centroid_error_px": {k: round(v, 4) for k, v in centroid_errors.items()},
            "action_label_device_axes_m": command,
            "device_sign_mapping": signs,
            "direction": {"x": "positive" if displacement[0] >= 0 else "negative",
                          "y": "positive" if displacement[1] >= 0 else "negative"},
            "magnitude_m": round(math.hypot(*displacement), 6),
            "units": {"position": "meter", "action": "meter", "camera_yaw": "radian"},
            "image_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "target_relation_qa": {"relative_position_base_xy_m": [round(displacement[0], 6), round(displacement[1], 6)]},
            "caption": f"Cup at {target[0]:.2f},{target[1]:.2f} m relative to the robot base."}
        return {"record_id": frame_id, "record_type": record_type,
                "scene_id": scene_id, "scene_family": family, "split": split,
                "viewpoint_family": "withheld_rear_oblique" if split == "test" else "front_oblique",
                "episode_id": scene_id + "-episode-00", "device_id": device,
                "condition": condition, "pair_id": pair_id, "pair_side": side,
                "asset_path": asset, "actor_inputs": actor, "evaluator_only": evaluator}

    for scene_index in range(scenes):
        # Round-robin balances each held-out scene family and preserves split
        # isolation at both family and scene/episode level.
        family_index = scene_index % len(families)
        family = families[family_index]
        split = split_for_family[family]
        scene_id = f"scene-{scene_index:04d}"
        device = f"device-{scene_index:04d}"
        signs = {axis: rng.choice((-1, 1)) for axis in ("x", "y")}
        base_yaw = math.radians(rng.uniform(125, 150) if split == "test" else rng.uniform(20, 55))
        # 1) Camera-only: two distinct target relations per calibrated device;
        # within each pair only the actual camera pose/yaw changes.
        # Vary signs and magnitudes across scenes, independently of split and
        # appearance. Fixed within each camera intervention pair.
        magnitudes = (.06, .10, .14, .18)
        cup0 = (rng.choice(magnitudes), rng.choice(magnitudes))
        eef0 = (0.0, 0.0)
        camera_targets = (cup0, (-rng.choice(magnitudes), -rng.choice(magnitudes)))
        for relation_index, camera_target in enumerate(camera_targets):
            camera_pair = f"{scene_id}-camera-{relation_index}"
            for side, yaw in (("a", base_yaw), ("b", base_yaw + math.radians(24))):
                records.append(make_row(scene_id, family, split, device, "camera_only",
                                        camera_pair, side, yaw, camera_target, eef0, signs))
        # 2) Target-only: camera/eef fixed and cup changes world location.
        target_pair = f"{scene_id}-target"
        for side, target in (("a", (rng.choice(magnitudes), -rng.choice(magnitudes))),
                             ("b", (-rng.choice(magnitudes), rng.choice(magnitudes)))):
            records.append(make_row(scene_id, family, split, device, "target_only",
                                    target_pair, side, base_yaw, target, eef0, signs))

        # Four direct/reversed calibration probes are physical, rendered
        # gripper-marker movements. The actor sees numeric command and RGB
        # before/after frames; device mapping remains evaluator-only.
        calibration = []
        calib_yaw = base_yaw
        position = (0.0, 0.0)
        before_id = f"{scene_id}-calibration-origin"
        before_asset, before_rgb, before_camera = render(before_id, family_index, calib_yaw, (.16, .11), position)
        before_expected = project_world_point([position[0], position[1], .85],
            before_camera["camera_position_world_m"],
            before_camera["camera_rotation_world_from_camera"], before_camera["camera_intrinsics"])
        before_pixel, _ = marker_centroid(before_rgb, "eef", before_expected[:2])
        for i, axis in enumerate(("x", "y", "x", "y")):
            numerical_sign = 1 if i < 2 else -1
            command = {"x": 0.0, "y": 0.0}
            command[axis] = numerical_sign * .035
            displacement = (command["x"] * signs["x"], command["y"] * signs["y"])
            next_position = (position[0] + displacement[0], position[1] + displacement[1])
            frame_id = f"{scene_id}-calibration-{i}"
            asset, rgb, camera = render(frame_id, family_index, calib_yaw, (.16, .11), next_position)
            after_expected = project_world_point([next_position[0], next_position[1], .85],
                camera["camera_position_world_m"],
                camera["camera_rotation_world_from_camera"], camera["camera_intrinsics"])
            after_pixel, _ = marker_centroid(rgb, "eef", after_expected[:2])
            observation = {"command_numeric_device_axes_m": command,
                "eef_before_position_robot_base_xy_m": [round(position[0], 6), round(position[1], 6)],
                "eef_after_position_robot_base_xy_m": [round(next_position[0], 6), round(next_position[1], 6)],
                "rgb_before_path": before_asset,
                "rgb_after_path": asset,
                "eef_before_pixel_xy": [round(v, 4) for v in before_pixel],
                "eef_after_pixel_xy": [round(v, 4) for v in after_pixel],
                "camera_calibration": {"yaw_rad": round(calib_yaw, 8),
                                        "intrinsics": camera["camera_intrinsics"]}}
            calibration.append(observation)
            records.append({"record_id": frame_id, "record_type": "calibration",
                "scene_id": scene_id, "scene_family": family, "split": split,
                "viewpoint_family": "withheld_rear_oblique" if split == "test" else "front_oblique",
                "episode_id": scene_id + "-episode-00", "device_id": device,
                "condition": "calibration", "pair_id": f"{scene_id}-calibration", "pair_side": str(i),
                "asset_path": asset,
                "actor_inputs": {"rgb_path": asset,
                    "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                    "command_numeric_device_axes_m": command,
                    "observed_eef_image": asset,
                    "calibration_observations": calibration.copy()},
                "evaluator_only": {**camera, "eef_world_position_m": [*map(lambda v: round(v, 6), next_position), .817],
                    "previous_eef_world_position_m": [round(position[0], 6), round(position[1], 6), .817],
                    "observed_displacement_robot_base_m": [round(displacement[0], 6), round(displacement[1], 6)],
                    "numerical_command_device_axes_m": command, "device_sign_mapping": signs,
                    "units": {"position": "meter", "action": "meter"}}})
            position = next_position
            before_asset, before_rgb = asset, rgb
            before_pixel = after_pixel
        calibration_by_scene[scene_id] = calibration
        # Separate prediction transitions from the fixed calibration probes.
        # Predicting a missing member of the four-probe calibration set admits
        # a command-complement shortcut without inspecting either image.
        origin_asset = calibration[0]["rgb_before_path"]
        origin_pixel = calibration[0]["eef_before_pixel_xy"]
        for index in range(4):
            command = {axis: round(rng.uniform(.015, .055) * rng.choice((-1, 1)), 6)
                       for axis in ("x", "y")}
            displacement = tuple(command[axis] * signs[axis] for axis in ("x", "y"))
            frame_id = f"{scene_id}-independent-transition-{index}"
            asset, rgb, camera = render(frame_id, family_index, calib_yaw, (.16, .11), displacement)
            expected = project_world_point([*displacement, .85], camera["camera_position_world_m"],
                camera["camera_rotation_world_from_camera"], camera["camera_intrinsics"])
            pixel, _ = marker_centroid(rgb, "eef", expected[:2])
            records.append({"record_id": frame_id, "record_type": "inverse_dynamics",
                "scene_id": scene_id, "scene_family": family, "split": split,
                "device_id": device, "condition": "independent_transition",
                "episode_id": scene_id + "-episode-01", "asset_path": asset,
                "actor_inputs": {"rgb_path": asset,
                    "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                    "transition_images": [origin_asset, asset], "calibration_observations": []},
                "evaluator_only": {**camera, "device_sign_mapping": signs,
                    "numerical_command_device_axes_m": command,
                    "observed_displacement_robot_base_m": list(displacement),
                    "observed_pixel_delta": [round(pixel[i] - origin_pixel[i], 4) for i in range(2)]}})

    # Each imitation view receives the full numerical calibration history for
    # that device, so all action/language arms use the same interaction context.
    for row in records:
        row["actor_inputs"]["calibration_observations"] = calibration_by_scene[row["scene_id"]]

    # A matched video arm is represented by a deterministic, ordered RGB-frame
    # sequence, avoiding codec variation and keeping the original images usable.
    # Language arms point to the same observation/command rows. QA/captions are
    # evaluator-only and intentionally never copied into these arm manifests.
    arms = {name: [] for name in ("numeric_action_transitions", "intact_numerical_actions", "matched_passive_video",
                                  "shuffled_commands_within_conditions", "relevant_language",
                                  "formatmatched_irrelevant_language")}
    for row in records:
        if row["record_type"] != "calibration":
            continue
        obs = row["actor_inputs"]["calibration_observations"][int(row["pair_side"])]
        arms["numeric_action_transitions"].append({
            "record_id": row["record_id"], "scene_id": row["scene_id"],
            "scene_family": row["scene_family"], "split": row["split"],
            "rgb_before_path": obs["rgb_before_path"], "rgb_after_path": obs["rgb_after_path"],
            "command_numeric_device_axes_m": obs["command_numeric_device_axes_m"],
            "eef_before_position_robot_base_xy_m": obs["eef_before_position_robot_base_xy_m"],
            "eef_after_position_robot_base_xy_m": obs["eef_after_position_robot_base_xy_m"],
            "eef_before_pixel_xy": obs["eef_before_pixel_xy"],
            "eef_after_pixel_xy": obs["eef_after_pixel_xy"]})
        if obs["command_numeric_device_axes_m"] != row["actor_inputs"]["command_numeric_device_axes_m"]:
            raise RuntimeError("Calibration row command disagrees with its indexed probe")
    imitation = [r for r in records if r["record_type"] == "imitation"]
    videos = {}
    for pair_id in sorted({r["pair_id"] for r in imitation}):
        pair_rows = sorted((r for r in imitation if r["pair_id"] == pair_id),
                           key=lambda r: r["pair_side"])
        video_path = root / "videos" / f"{pair_id}.mp4"
        video_path.parent.mkdir(exist_ok=True)
        frames = np.stack([iio.imread(image_root / r["asset_path"].split("/", 1)[1])
                           for r in pair_rows])
        iio.imwrite(video_path, frames, fps=2, codec="libx264")
        videos[pair_id] = str(video_path.relative_to(root))
    for row in imitation:
        common = {"record_id": row["record_id"], "scene_id": row["scene_id"],
                  "scene_family": row["scene_family"], "split": row["split"],
                  "episode_id": row["episode_id"], "condition": row["condition"],
                  "rgb_path": row["actor_inputs"]["rgb_path"],
                  "calibration_observations": row["actor_inputs"]["calibration_observations"]}
        arms["intact_numerical_actions"].append({**common, "target": row["evaluator_only"]["action_label_device_axes_m"]})
        arms["matched_passive_video"].append({**common, "passive_video_path": videos[row["pair_id"]],
                                               "frame_index": 0 if row["pair_side"] == "a" else 1})
        arms["relevant_language"].append({**common, "target": row["actor_inputs"]["goal_language"]})
        arms["formatmatched_irrelevant_language"].append({**common, "target": "Describe the tabletop scene."})
    # Shuffle labels within device, condition, split, and family. The two
    # camera-only target relations per device ensure that shuffle is nontrivial
    # without mixing device sign mappings.
    groups = {}
    for row in imitation:
        key = (row["split"], row["scene_family"], row["device_id"], row["condition"])
        groups.setdefault(key, []).append(row)
    shuffle_changes = 0
    shuffle_changes_by_condition = {"camera_only": 0, "target_only": 0}
    for key, group in groups.items():
        vals = [r["evaluator_only"]["action_label_device_axes_m"] for r in group]
        shuffled = vals[1:] + vals[:1]
        for row, val in zip(group, shuffled):
            arms["shuffled_commands_within_conditions"].append({
                "record_id": row["record_id"], "scene_id": row["scene_id"],
                "scene_family": row["scene_family"], "split": row["split"],
                "episode_id": row["episode_id"], "condition": row["condition"],
                "rgb_path": row["actor_inputs"]["rgb_path"],
                "calibration_observations": row["actor_inputs"]["calibration_observations"],
                "target": val})
            shuffle_changes += val != row["evaluator_only"]["action_label_device_axes_m"]
            shuffle_changes_by_condition[row["condition"]] += val != row["evaluator_only"]["action_label_device_axes_m"]

    if any(shuffle_changes_by_condition[condition] == 0 for condition in shuffle_changes_by_condition):
        raise RuntimeError(f"shuffled controls are degenerate: {shuffle_changes_by_condition}")

    validate_rendered_records(records)
    # Check every serialized asset pointer before the artifact can be marked
    # train-eligible. Validate decoded RGB hashes against recorded pixel hashes.
    verified_rgb = set()
    for row in records:
        for rel in (row["asset_path"], row["actor_inputs"]["rgb_path"]):
            path = root / rel
            if not path.is_file():
                raise RuntimeError(f"record references missing asset: {rel}")
        rgb_path = root / row["actor_inputs"]["rgb_path"]
        digest = hashlib.sha256(iio.imread(rgb_path).tobytes()).hexdigest()
        if digest != row["actor_inputs"]["rgb_sha256"]:
            raise RuntimeError(f"decoded RGB hash mismatch: {row['record_id']}")
        verified_rgb.add(row["actor_inputs"]["rgb_path"])
        for observation in row["actor_inputs"].get("calibration_observations", []):
            for key in ("rgb_before_path", "rgb_after_path"):
                rel = observation[key]
                if not (root / rel).is_file():
                    raise RuntimeError(f"calibration references missing asset: {rel}")
    for arm_name, arm_rows in arms.items():
        for arm_row in arm_rows:
            for key in ("rgb_path", "passive_video_path"):
                rel = arm_row.get(key)
                if rel and not (root / rel).is_file():
                    raise RuntimeError(f"{arm_name} references missing asset: {rel}")
    record_path = root / "records.jsonl"
    with record_path.open("w") as f:
        for row in records:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    (root / "training-arms.json").write_text(json.dumps(arms, indent=2, sort_keys=True) + "\n")
    family_sets = {split: sorted(f for f, assigned in split_for_family.items() if assigned == split)
                   for split in ("discovery", "dev", "test")}
    report = {"kind": "mujoco_rendered_camera_frame_transfer", "train_eligible": True,
        "seed": seed, "scene_count": scenes, "record_count": len(records), "rendered_rgb_count": rendered,
        "rgb_shape": [height, width, 3], "render_proof": {"unique_rgb_sha256": len(set(frame_hashes)),
            "first_frame_sha256": frame_hashes[0], "renderer": f"MuJoCo {version('mujoco')}",
            "blank_frame_rejected": True, "all_frames_saved_as_png": True,
            "all_referenced_assets_exist": True, "decoded_rgb_hashes_verified": len(verified_rgb)},
        "split_by_scene_family": family_sets,
        "withheld_viewpoint_family": "withheld_rear_oblique",
        "viewpoint_family_splits": {"front_oblique": ["discovery", "dev"],
                                    "withheld_rear_oblique": ["test"]},
        "device_mappings_randomized_per_device": True,
        "calibration_event_count": scenes * 4,
        "independent_prediction_transition_count": scenes * 4,
        "arm_record_counts": {k: len(v) for k, v in arms.items()},
        "shuffled_command_change_count": int(shuffle_changes),
        "unique_required_displacements": len({tuple(r["evaluator_only"]["required_robot_base_displacement_m"])
                                               for r in imitation}),
        "shuffled_command_change_count_by_condition": shuffle_changes_by_condition,
        "actor_evaluator_separation": "actor_inputs contain RGB references, numeric commands, and task language only; mappings and state labels live in evaluator_only",
        "qa_and_captions": "evaluator_only; excluded from all action-to-language training arms",
        "units": {"positions_and_actions": "meter", "camera_angles": "radian"},
        "artifact_path": str(root), "records_path": str(record_path),
        "python": platform.python_version(), "packages": {"numpy": version("numpy"), "mujoco": version("mujoco")},
        "provenance_lock": provenance_lock}
    (root / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def main(scenes: int = 60, seed: int = 7, width: int = 128, height: int = 128,
         output: str = "artifacts/rendered-frames-manifest.json"):
    report = render_dataset.remote(seed, scenes, width, height, lock)
    # Local output is metadata only. RGB and record assets remain on sep-data.
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))
