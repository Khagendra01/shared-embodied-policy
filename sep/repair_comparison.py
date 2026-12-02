"""Strict descriptive comparison for paired physical correction-repair pilots."""
from __future__ import annotations

import math
import re
from typing import Any


_CONDITIONS = ("clean", "recoverable_slip", "ambiguous")
_MODES = ("worker_only", "oracle_checkpoint")
_ROLE_WEIGHTS = {"worker": 1.0, "supervisor": 0.0, "language_retention": 0.0}


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _gpu_name(value: Any, token: str) -> bool:
    return (isinstance(value, str) and
            re.search(rf"(?<![a-z0-9]){re.escape(token.lower())}(?![a-z0-9])",
                      value.lower()) is not None)


def _validate_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    _expect(protocol.get("status") == "frozen_before_training",
            "protocol must be frozen before training")
    _expect(protocol.get("seed") == 7 and protocol.get("steps") == 50,
            "protocol must fix seed=7 and 50 training steps")
    _expect(math.isclose(float(protocol.get("learning_rate", -1)), 1e-5,
                         rel_tol=1e-9, abs_tol=0.),
            "protocol must fix learning_rate=1e-5")
    _expect(protocol.get("role_weights") == _ROLE_WEIGHTS,
            "protocol role weights must be worker=1, supervisor=0, retention=0")
    _expect(protocol.get("history_steps") == 8 and protocol.get("camera_model") == "orbit_external_v2",
            "protocol must use eight-step history and orbit_external_v2")
    _expect(_gpu_name(protocol.get("training_gpu"), "a100") and
            _gpu_name(protocol.get("evaluation_gpu"), "a10"),
            "protocol must specify A100 training and A10 evaluation GPUs")
    physical = protocol.get("physical_evaluation", {})
    _expect(physical.get("family") == "train" and physical.get("reset_seed") == 0 and
            physical.get("conditions") == list(_CONDITIONS) and
            physical.get("modes") == list(_MODES),
            "protocol physical evaluation must pair the exact train/seed0 mode-condition matrix")
    _expect(physical.get("physical_step_cap") == 500 and
            physical.get("terminal_settle_steps") == 20 and
            physical.get("required_consecutive_released_states") == 5,
            "protocol must fix the 500-step cap and strict 20-step/5-state terminal check")
    _expect(isinstance(protocol.get("records"), dict) and
            set(protocol["records"]) == {"correction", "demonstration"},
            "protocol must identify the two arm-specific records files")
    _expect(protocol.get("initial_training_dir"),
            "protocol must identify the fixed planned initial training checkpoint")
    return physical


def _validate_training(training: dict[str, Any], protocol: dict[str, Any], arm: str) -> None:
    _expect(training.get("seed") == protocol["seed"], f"{arm} training seed differs from protocol")
    _expect(training.get("steps") == protocol["steps"], f"{arm} training steps differ from protocol")
    _expect(math.isclose(float(training.get("learning_rate", -1)),
                         float(protocol["learning_rate"]), rel_tol=1e-9, abs_tol=0.),
            f"{arm} learning rate differs from protocol")
    _expect(training.get("num_images") == 4, f"{arm} training must use four images")
    _expect(training.get("initial_training_dir") == protocol["initial_training_dir"],
            f"{arm} did not start from the frozen initial training directory")
    _expect(training.get("records_path") == protocol["records"].get(arm),
            f"{arm} training records path differs from the frozen protocol")
    _expect(training.get("role_weights_override") == _ROLE_WEIGHTS,
            f"{arm} role weight override differs from protocol")
    actual = training.get("role_weights_per_update", {})
    _expect(set(actual) == set(_ROLE_WEIGHTS) and all(
        math.isclose(float(actual[key]), expected, rel_tol=0., abs_tol=1e-9)
        for key, expected in _ROLE_WEIGHTS.items()),
        f"{arm} per-update role weights differ from protocol")
    _expect(_gpu_name(training.get("gpu_name"), "a100") and
            _gpu_name(training.get("gpu_name"), "40gb"),
            f"{arm} training must run on an A100 40GB")


def _valid_slip(episode: dict[str, Any]) -> bool:
    labels = episode.get("fault_evaluator_labels")
    return bool(episode.get("condition_valid") is True and
                episode.get("fault_valid") is True and isinstance(labels, dict) and
                labels.get("fault_valid") is True and labels.get("held_before") is True and
                labels.get("held_after") is False)


def _episode_index(pilot: dict[str, Any], protocol: dict[str, Any], arm: str
                   ) -> dict[tuple[str, str], dict[str, Any]]:
    _expect(pilot.get("camera_model") == protocol["camera_model"],
            f"{arm} pilot camera model differs from protocol")
    _expect(pilot.get("actor_history_steps") == protocol["history_steps"],
            f"{arm} pilot history length differs from protocol")
    _expect(_gpu_name(pilot.get("gpu_name"), "a10"),
            f"{arm} pilot reported GPU {pilot.get('gpu_name')!r} does not match the frozen A10 name contract")
    physical = protocol["physical_evaluation"]
    episodes = pilot.get("episodes")
    _expect(isinstance(episodes, list) and len(episodes) == 6,
            f"{arm} pilot must contain exactly six planned episodes")
    index = {}
    for episode in episodes:
        _expect(episode.get("family") == physical["family"],
                f"{arm} pilot contains an episode from an unplanned family")
        key = (episode.get("mode"), episode.get("condition"))
        _expect(key[0] in _MODES and key[1] in _CONDITIONS,
                f"{arm} pilot contains an unplanned mode/condition key {key}")
        if key in index:
            raise ValueError(f"{arm} pilot has duplicate evaluation key {key}")
        _expect(episode.get("seed") == physical["reset_seed"],
                f"{arm} episode {key} reset seed differs from protocol")
        _expect(episode.get("camera_model", pilot.get("camera_model")) == protocol["camera_model"],
                f"{arm} episode {key} camera model differs from protocol")
        _expect(episode.get("actor_history_steps", pilot.get("actor_history_steps")) == 8,
                f"{arm} episode {key} history length differs from protocol")
        _expect(episode.get("num_images") == 4,
                f"{arm} episode {key} must use four images")
        _expect(isinstance(episode.get("initial_actor_proprio_sha256"), str) and
                episode["initial_actor_proprio_sha256"],
                f"{arm} episode {key} lacks initial actor proprio hash")
        _expect(type(episode.get("success")) is bool and
                type(episode.get("physical_steps")) is int,
                f"{arm} episode {key} lacks success/physical-step outcome")
        _expect(31 <= episode["physical_steps"] <= physical.get("physical_step_cap", 500),
                f"{arm} episode {key} physical steps are outside the planned cap")
        if episode["success"]:
            terminal = episode.get("terminal_verification")
            _expect(isinstance(terminal, dict) and terminal.get("success") is True and
                    terminal.get("steps") == physical["terminal_settle_steps"],
                    f"{arm} successful episode {key} lacks strict terminal verification")
        if pilot.get("training_dir") is not None:
            _expect(episode.get("training_dir", pilot["training_dir"]) == pilot["training_dir"],
                    f"{arm} episode {key} training directory differs from pilot")
        index[key] = episode
    expected = {(mode, condition) for mode in _MODES for condition in _CONDITIONS}
    _expect(set(index) == expected,
            f"{arm} pilot must contain exactly the six planned mode-condition episodes")
    return index


def compare_repair_pilots(correction_training: dict[str, Any],
                          demo_training: dict[str, Any],
                          correction_pilot: dict[str, Any],
                          demo_pilot: dict[str, Any],
                          correction_audit: dict[str, Any],
                          demo_audit: dict[str, Any],
                          protocol: dict[str, Any]) -> dict[str, Any]:
    """Validate planned pair structure and return descriptive physical outcomes.

    This compares two intentionally different trained checkpoints. It does not
    estimate uncertainty, test efficacy, or establish generalization.
    """
    physical = _validate_protocol(protocol)
    _validate_training(correction_training, protocol, "correction")
    _validate_training(demo_training, protocol, "demonstration")
    _expect(isinstance(correction_training.get("artifact_path"), str) and
            isinstance(demo_training.get("artifact_path"), str),
            "training reports must identify their saved artifact directories")
    _expect(correction_pilot.get("training_dir") == correction_training.get("artifact_path"),
            "correction pilot training_dir does not match its trained artifact")
    _expect(demo_pilot.get("training_dir") == demo_training.get("artifact_path"),
            "demonstration pilot training_dir does not match its trained artifact")
    _expect(correction_training.get("checkpoint_path") == demo_training.get("checkpoint_path"),
            "training arms must use the same fixed foundation checkpoint")
    _expect(isinstance(correction_training.get("checkpoint_path"), str) and
            bool(correction_training["checkpoint_path"]),
            "training reports must identify the fixed foundation checkpoint")
    _expect(correction_training.get("initial_training_dir") == demo_training.get("initial_training_dir"),
            "training arms must share the same initial training directory")
    _expect(correction_audit.get("passed") is True, "correction training artifact audit failed")
    _expect(demo_audit.get("passed") is True, "demonstration training artifact audit failed")

    correction = _episode_index(correction_pilot, protocol, "correction")
    demonstration = _episode_index(demo_pilot, protocol, "demonstration")
    hash_mismatches = []
    for key in sorted(correction):
        if correction[key]["initial_actor_proprio_sha256"] != demonstration[key]["initial_actor_proprio_sha256"]:
            hash_mismatches.append({"mode": key[0], "condition": key[1],
                                    "correction_sha256": correction[key]["initial_actor_proprio_sha256"],
                                    "demonstration_sha256": demonstration[key]["initial_actor_proprio_sha256"]})
    _expect(not hash_mismatches,
            "paired correction/demo episodes have mismatched initial actor proprio hashes")

    invalid_slips = []
    for arm, episodes in (("correction", correction), ("demonstration", demonstration)):
        for mode in _MODES:
            episode = episodes[(mode, "recoverable_slip")]
            if not _valid_slip(episode):
                invalid_slips.append({"arm": arm, "mode": mode,
                                      "reason": "valid held-before/dropped-after physical fault was not confirmed"})

    condition_matrix = []
    success_counts = {arm: {mode: {"successes": 0, "episodes": len(_CONDITIONS)}
                            for mode in _MODES}
                      for arm in ("correction", "demonstration")}
    for condition in _CONDITIONS:
        paired = {"condition": condition, "modes": {}}
        for mode in _MODES:
            c = correction[(mode, condition)]
            d = demonstration[(mode, condition)]
            success_counts["correction"][mode]["successes"] += int(c["success"])
            success_counts["demonstration"][mode]["successes"] += int(d["success"])
            paired["modes"][mode] = {
                "correction": {"success": c["success"], "physical_steps": c["physical_steps"],
                               "bddl_success": c.get("bddl_success"), "gripper_open": c.get("gripper_open")},
                "demonstration": {"success": d["success"], "physical_steps": d["physical_steps"],
                                  "bddl_success": d.get("bddl_success"), "gripper_open": d.get("gripper_open")},
                "both_success": bool(c["success"] and d["success"]),
            }
        condition_matrix.append(paired)

    qualified = not invalid_slips
    source_limit = protocol.get("controls_limit",
        "Historical demonstration controller differs from newly qualified correction controller; not a pure causal comparison.")
    if invalid_slips:
        source_limit += " Invalid physical slip means this contrast is not qualified as a recovery comparison."
    return {
        "kind": "paired_correction_repair_pilot_comparison",
        "protocol_status": protocol["status"],
        "design_validated": True,
        "contrast_qualified_for_physical_slip": qualified,
        "qualification_reasons": invalid_slips,
        "training": {"steps": protocol["steps"], "seed": protocol["seed"],
                     "learning_rate": protocol["learning_rate"],
                     "role_weights": dict(_ROLE_WEIGHTS),
                     "initial_training_dir": protocol["initial_training_dir"],
                     "foundation_checkpoint": correction_training.get("checkpoint_path"),
                     "model_identity_note": "The trained checkpoints intentionally differ; core/checkpoint identity is not asserted.",
                     "correction_gpu": correction_training.get("gpu_name"),
                     "demonstration_gpu": demo_training.get("gpu_name")},
        "audit_status": {"correction_passed": True, "demonstration_passed": True},
        "evaluation": {"family": physical["family"], "reset_seed": physical["reset_seed"],
                       "camera_model": protocol["camera_model"],
                       "history_steps": protocol["history_steps"],
                       "evaluation_gpu": correction_pilot.get("gpu_name"),
                       "success_counts_by_mode": success_counts,
                       "paired_condition_outcomes": condition_matrix,
                       "valid_slip_faults": not invalid_slips,
                       "invalid_slip_reasons": invalid_slips},
        "limitations": [source_limit,
                        "One fixed training reset and three correlated conditions; descriptive outcomes only.",
                        "No confidence intervals, p-values, efficacy claim, or generalization claim.",
                        "Physical success requires the pilot's strict terminal criterion; this report does not add a new test."],
    }


__all__ = ["compare_repair_pilots"]
