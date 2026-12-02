"""Compare the paired reports from a bounded same-worker goal-message pilot."""
from __future__ import annotations

from typing import Any


VARIANTS = ("original_task", "regrasp_then_finish_v1", "worker_only")
CONDITIONS = ("clean", "recoverable_slip", "ambiguous")
EXPECTED_MODES = {
    "original_task": ("oracle_checkpoint", "original_task"),
    "regrasp_then_finish_v1": ("oracle_checkpoint", "regrasp_then_finish_v1"),
    "worker_only": ("worker_only", "original_task"),
}


def compare_goal_pilot(summary: dict[str, Any], children: dict[str, dict[str, Any]],
                       audits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Validate and describe three paired variants without efficacy inference.

    Inputs are parsed report dictionaries. Trace auditing is represented by the
    supplied per-child audit results and must have passed before comparison.
    """
    if not isinstance(summary, dict) or not isinstance(children, dict) or not isinstance(audits, dict):
        raise ValueError("summary, children, and audits must be dictionaries")
    if set(children) != set(VARIANTS):
        raise ValueError(f"children must contain exactly {list(VARIANTS)}")
    if set(audits) != set(VARIANTS):
        raise ValueError(f"audits must contain exactly {list(VARIANTS)}")
    if summary.get("kind") != "same_worker_goal_message_development_pilot":
        raise ValueError("summary kind is not a same-worker goal-message pilot")
    if summary.get("same_runtime_across_goal_variants") is not True:
        raise ValueError("pilot did not declare one shared runtime across goal variants")
    if summary.get("checkpoint_files_unchanged") is not True:
        raise ValueError("checkpoint files changed during the pilot")
    training_dir = summary.get("training_dir")
    gpu_name = summary.get("gpu_name")
    if not isinstance(training_dir, str) or not training_dir or not isinstance(gpu_name, str) or not gpu_name:
        raise ValueError("summary must declare training_dir and gpu_name")
    variant_paths = summary.get("goal_variant_paths")
    if not isinstance(variant_paths, dict) or set(variant_paths) != set(VARIANTS):
        raise ValueError("summary goal_variant_paths must name exactly the three variants")

    by_condition: dict[str, dict[str, dict[str, Any]]] = {condition: {} for condition in CONDITIONS}
    identity_by_condition: dict[str, tuple[Any, ...]] = {}
    for variant in VARIANTS:
        child = children[variant]
        audit = audits[variant]
        if not isinstance(child, dict) or not isinstance(audit, dict):
            raise ValueError(f"{variant} child and audit must be dictionaries")
        if audit.get("passed") is not True or audit.get("failures") != []:
            raise ValueError(f"{variant} checkpoint audit did not pass")
        if child.get("training_dir") != training_dir:
            raise ValueError(f"{variant} uses a different training_dir")
        if child.get("gpu_name") != gpu_name:
            raise ValueError(f"{variant} uses a different GPU than the summary")
        actor_mode, goal_mode = EXPECTED_MODES[variant]
        if child.get("revision_goal_mode") != goal_mode:
            raise ValueError(f"{variant} has the wrong revision_goal_mode")
        if variant_paths[variant] != child.get("artifact_path"):
            raise ValueError(f"{variant} artifact_path disagrees with summary")
        episodes = child.get("episodes")
        if not isinstance(episodes, list) or len(episodes) != len(CONDITIONS):
            raise ValueError(f"{variant} must have exactly three pilot episodes")
        episodes_by_condition = {}
        for episode in episodes:
            if not isinstance(episode, dict):
                raise ValueError(f"{variant} contains a non-object episode")
            condition = episode.get("condition")
            if condition not in CONDITIONS or condition in episodes_by_condition:
                raise ValueError(f"{variant} has an unexpected or duplicate condition")
            if episode.get("mode") != actor_mode:
                raise ValueError(f"{variant}/{condition} has unexpected actor mode")
            if (episode.get("family") != "train" or episode.get("seed") != 0 or
                    episode.get("camera_model") != "orbit_external_v2" or
                    episode.get("actor_history_steps") != 8 or episode.get("num_images") != 4):
                raise ValueError(f"{variant}/{condition} differs from the registered pilot reset")
            identity = (episode.get("seed"), episode.get("family"), episode.get("camera_model"),
                        episode.get("actor_history_steps"), episode.get("num_images"),
                        episode.get("initial_actor_proprio_sha256"))
            if not isinstance(identity[-1], str) or not identity[-1]:
                raise ValueError(f"{variant}/{condition} lacks initial proprio hash")
            if condition in identity_by_condition and identity_by_condition[condition] != identity:
                raise ValueError(f"{condition} reset identity or initial proprio differs across variants")
            identity_by_condition[condition] = identity
            success = episode.get("success")
            status = episode.get("status")
            terminal = episode.get("terminal_verification")
            if type(success) is not bool or (success != (status == "success")):
                raise ValueError(f"{variant}/{condition} success and status disagree")
            terminal_ok = (episode.get("bddl_success") is True and episode.get("gripper_open") is True and
                           isinstance(terminal, dict) and terminal.get("success") is True and
                           terminal.get("steps") == 20)
            if success != terminal_ok:
                raise ValueError(f"{variant}/{condition} success disagrees with stable terminal verification")
            if condition == "recoverable_slip":
                labels = episode.get("fault_evaluator_labels")
                valid_slip = (episode.get("fault_valid") is True and episode.get("condition_valid") is True and
                              isinstance(labels, dict) and labels.get("held_before") is True and
                              labels.get("held_after") is False and labels.get("fault_valid") is True)
                if not valid_slip:
                    raise ValueError(f"{variant} recoverable_slip evaluator labels are invalid")
                if episode.get("recovery_success") is not success:
                    raise ValueError(f"{variant} recoverable_slip recovery_success disagrees with terminal success")
            episodes_by_condition[condition] = episode
        if set(episodes_by_condition) != set(CONDITIONS):
            raise ValueError(f"{variant} episode condition matrix is incomplete")
        for condition in CONDITIONS:
            by_condition[condition][variant] = episodes_by_condition[condition]

    outcomes = {}
    for condition in CONDITIONS:
        outcomes[condition] = {
            variant: {
                "success": by_condition[condition][variant]["success"],
                "status": by_condition[condition][variant]["status"],
                "stop_reason": by_condition[condition][variant].get("stop_reason"),
                "recovery_success": by_condition[condition][variant].get("recovery_success"),
            }
            for variant in VARIANTS
        }
    recovery_competence = all(
        by_condition["recoverable_slip"][variant].get("recovery_success") is True
        for variant in VARIANTS
    )
    return {
        "kind": "paired_goal_message_pilot_comparison",
        "training_dir": training_dir,
        "gpu_name": gpu_name,
        "conditions": outcomes,
        "recovery_competence": recovery_competence,
        "recovery_competence_scope": "false if any of the three single recoverable-slip cases fails; not a general competence estimate",
        "inference_limits": [
            "single reset per condition and variant",
            "no p-values or population-level inference",
            "no generalization claim",
            "no causal benefit claim from these paired observations",
        ],
    }
