"""Evidence gates and declared comparisons; no experimental result is inferred."""
from __future__ import annotations

SYSTEM_ARMS = ("worker_only", "single_context", "tied_pair", "scripted_visual", "oracle")
TRANSFER_ARMS = {
    "action_to_language": ("intact_actions", "matched_passive_video", "shuffled_commands"),
    "language_to_action": ("relevant_frame_language", "matched_irrelevant_language"),
}


def inspect_gates(evidence: dict) -> dict:
    """Keep optional extensions conditional on observed prerequisites."""
    custom = evidence.get("custom_task", {})
    shared = evidence.get("shared_training", {})
    systems = evidence.get("systems", {})
    transfer = evidence.get("transfer", {})
    task_ready = all(custom.get(name) is True for name in (
        "oracle_clean_success", "oracle_recovery_success", "ambiguous_evidence_logged"))
    training_ready = task_ready and all(shared.get(name) is True for name in (
        "same_parameter_objects", "optimizer_unique", "worker_core_gradients", "supervisor_core_gradients"))
    return {
        "custom_task_ready": task_ready,
        "shared_training_verified": training_ready,
        "systems_comparison_ready": training_ready and systems.get("all_arms_evaluated") is True,
        "causal_interventions_eligible": transfer.get("heldout_behavioral_transfer") is True,
        "latent_communication_eligible": systems.get("private_message_information_useful") is True,
        "adaptive_depth_eligible": (shared.get("dense_control_competent") is True
                                    and systems.get("latency_measured") is True),
        "deployment_learning_eligible": evidence.get("persistent_learning_baseline") is True,
    }


def contrast_status(estimate: float, lower: float, upper: float, useful_effect: float) -> str:
    if lower > upper or not lower <= estimate <= upper or useful_effect <= 0:
        raise ValueError("Invalid interval or practical effect threshold")
    if lower > useful_effect:
        return "useful_positive_effect"
    if upper < 0:
        return "negative_effect"
    if lower <= 0 and upper >= useful_effect:
        return "inconclusive_more_evidence_needed"
    return "no_established_useful_gain"
