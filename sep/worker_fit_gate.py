"""Protocol-bound gate for read-only train-state worker-fit audits."""
from __future__ import annotations

import math
from typing import Any


def evaluate_fit_gate(report: dict, protocol: dict) -> dict:
    """Evaluate declared fit thresholds; passing is not physical efficacy evidence."""
    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    def record(name: str, passed: bool, observed: Any, threshold: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "observed": observed,
                       "threshold": threshold})
        if not passed:
            failures.append(name)

    if not isinstance(report, dict) or not isinstance(protocol, dict):
        return {"passed": False, "checks": [], "failure_reasons": ["report and protocol must be objects"],
                "interpretation_limit": "Train-state fit only; not physical efficacy evidence."}

    gate = protocol.get("post_training_gate", {})
    expected_path = protocol.get("records_path")
    record("audit_kind", report.get("kind") == "custom_cup_worker_train_fit_audit",
           report.get("kind"), "custom_cup_worker_train_fit_audit")
    record("records_path", isinstance(expected_path, str) and report.get("records_path") == expected_path,
           report.get("records_path"), expected_path)
    record("checkpoint_files_unchanged", report.get("checkpoint_files_unchanged") is True,
           report.get("checkpoint_files_unchanged"), True)
    record("train_worker_count", report.get("train_worker_count") == 34,
           report.get("train_worker_count"), 34)
    expected_sources = {"expert_collection": 17, "on_policy_privileged_expert_correction": 17}
    record("source_counts", report.get("source_counts") == expected_sources,
           report.get("source_counts"), expected_sources)

    rows = report.get("rows")
    rows_valid = isinstance(rows, list) and len(rows) == 34 and all(isinstance(row, dict) for row in rows)
    record("row_count", rows_valid, len(rows) if isinstance(rows, list) else None, 34)
    if not rows_valid:
        rows = []

    def finite_metric(value: Any) -> bool:
        return type(value) in (int, float) and math.isfinite(float(value))

    overall = report.get("overall")
    by_source = report.get("by_source")
    corr_name = "on_policy_privileged_expert_correction"
    anchor_name = "expert_collection"
    correction = by_source.get(corr_name) if isinstance(by_source, dict) else None
    anchor = by_source.get(anchor_name) if isinstance(by_source, dict) else None
    correction_mae = correction.get("mae_all_8x7") if isinstance(correction, dict) else None
    anchor_mae = anchor.get("mae_all_8x7") if isinstance(anchor, dict) else None
    record("overall_finite_mae", isinstance(overall, dict) and finite_metric(overall.get("mae_all_8x7")),
           overall.get("mae_all_8x7") if isinstance(overall, dict) else None, "finite")
    def valid_metrics(metrics: Any, expected_count: int, *, has_group_count: bool = True) -> bool:
        if not isinstance(metrics, dict) or (has_group_count and metrics.get("count") != expected_count):
            return False
        numeric_keys = ("mae_all_8x7", "mae_first_step_7", "gripper_binary_command_agreement",
                        "mean_abs_rotation_prediction", "mean_abs_rotation_target")
        if not all(finite_metric(metrics.get(key)) for key in numeric_keys):
            return False
        if not 0 <= metrics["gripper_binary_command_agreement"] <= 1:
            return False
        coords = metrics.get("mae_by_coordinate")
        if not isinstance(coords, list) or len(coords) != 7 or not all(finite_metric(v) for v in coords):
            return False
        if type(metrics.get("translation_sign_count")) is not int or metrics["translation_sign_count"] < 0:
            return False
        sign_score = metrics.get("translation_sign_agreement")
        if sign_score is not None and (not finite_metric(sign_score) or not 0 <= sign_score <= 1):
            return False
        return type(metrics.get("gripper_binary_count")) is int and metrics["gripper_binary_count"] == expected_count * 8

    record("overall_metrics_and_count_finite", valid_metrics(overall, 34), overall, "34 rows with finite metrics")
    record("per_source_metrics_and_counts_finite",
           isinstance(by_source, dict) and valid_metrics(by_source.get(corr_name), 17) and
           valid_metrics(by_source.get(anchor_name), 17),
           {"correction": correction, "anchor": anchor}, "17 rows per source with finite metrics")
    row_sources = {name: sum(row.get("source") == name for row in rows) for name in expected_sources}
    record("row_source_counts", row_sources == expected_sources, row_sources, expected_sources)
    row_metrics_finite = all(valid_metrics(row.get("metrics"), 1, has_group_count=False) for row in rows)
    record("all_row_metrics_and_counts_finite", row_metrics_finite, row_metrics_finite,
           "finite metrics and 8 gripper labels on every row")
    record("correction_count_and_mae", isinstance(correction, dict) and correction.get("count") == 17 and
           finite_metric(correction_mae),
           {"count": correction.get("count") if isinstance(correction, dict) else None,
            "mae_all_8x7": correction_mae}, {"count": 17, "mae_all_8x7": "finite"})
    record("anchor_count_and_mae", isinstance(anchor, dict) and anchor.get("count") == 17 and
           finite_metric(anchor_mae),
           {"count": anchor.get("count") if isinstance(anchor, dict) else None,
            "mae_all_8x7": anchor_mae}, {"count": 17, "mae_all_8x7": "finite"})

    correction_rows = [row for row in rows if row.get("source") == corr_name]
    identifiers = [(row.get("episode_id"), row.get("timestep")) for row in correction_rows]
    valid_ids = (len(correction_rows) == 17 and all(isinstance(ep, str) and ep and type(step) is int
                                                      for ep, step in identifiers) and
                 len(set(identifiers)) == 17)
    record("unique_correction_row_ids_and_physical_steps", valid_ids,
           {"count": len(correction_rows), "unique_count": len(set(identifiers))},
           "17 unique (episode_id, integer timestep) pairs")
    ordered_rows = sorted(correction_rows, key=lambda row: row.get("timestep")
                          if type(row.get("timestep")) is int else float("inf"))
    selected = ordered_rows[:2]
    record("two_postfault_correction_rows_available", len(selected) == 2,
           len(selected), 2)
    gate_mae = gate.get("correction_mae_max") if isinstance(gate, dict) else None
    gate_anchor = gate.get("anchor_mae_max") if isinstance(gate, dict) else None
    chunk_mae_limit = gate.get("first_two_postfault_chunk_mae_max_each") if isinstance(gate, dict) else None
    grip_min = gate.get("first_two_postfault_gripper_agreement_min_each") if isinstance(gate, dict) else None
    record("correction_mae_threshold", finite_metric(correction_mae) and finite_metric(gate_mae) and
           correction_mae <= gate_mae, correction_mae, gate_mae)
    record("anchor_mae_threshold", finite_metric(anchor_mae) and finite_metric(gate_anchor) and
           anchor_mae <= gate_anchor, anchor_mae, gate_anchor)

    for index, row in enumerate(selected):
        metrics = row.get("metrics") if isinstance(row, dict) else None
        mae = metrics.get("mae_all_8x7") if isinstance(metrics, dict) else None
        agreement = metrics.get("gripper_binary_command_agreement") if isinstance(metrics, dict) else None
        row_tag = f"earliest_postfault_row_{index + 1}"
        record(f"{row_tag}_finite_metrics", isinstance(metrics, dict) and finite_metric(mae) and
               finite_metric(agreement) and 0 <= agreement <= 1,
               {"mae_all_8x7": mae, "gripper_binary_command_agreement": agreement},
               "finite MAE and gripper agreement in [0,1]")
        record(f"{row_tag}_chunk_mae_threshold", finite_metric(mae) and finite_metric(chunk_mae_limit) and
               mae <= chunk_mae_limit, mae, chunk_mae_limit)
        record(f"{row_tag}_gripper_threshold", finite_metric(agreement) and finite_metric(grip_min) and
               agreement >= grip_min, agreement, grip_min)

    return {
        "kind": "custom_cup_worker_fit_gate",
        "passed": not failures,
        "checks": checks,
        "failure_reasons": failures,
        "selected_postfault_rows": [
            {"episode_id": row.get("episode_id"), "physical_timestep": row.get("timestep"),
             "mae_all_8x7": row.get("metrics", {}).get("mae_all_8x7"),
             "gripper_binary_command_agreement": row.get("metrics", {}).get("gripper_binary_command_agreement")}
            for row in selected
        ],
        "interpretation_limit": "Train-state fit gate only; passing does not establish physical efficacy, closed-loop recovery, or generalization.",
    }


__all__ = ["evaluate_fit_gate"]
