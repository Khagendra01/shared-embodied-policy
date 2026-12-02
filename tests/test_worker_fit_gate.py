import unittest

from sep.worker_fit_gate import evaluate_fit_gate


CORRECTION = "on_policy_privileged_expert_correction"
ANCHOR = "expert_collection"
RECORDS = "/data/cup-revision-goal-c049de7f6d8b/correction/records.jsonl"


def metrics(mae, grip=.95, count=1):
    return {"count": count, "mae_all_8x7": mae, "mae_first_step_7": mae,
            "mae_by_coordinate": [mae] * 7, "translation_sign_agreement": .9,
            "translation_sign_count": 30 if count != 1 else 8,
            "gripper_binary_command_agreement": grip,
            "gripper_binary_count": count * 8,
            "mean_abs_rotation_prediction": .01, "mean_abs_rotation_target": .02}


def report(corr_mae=.07, anchor_mae=.12, early_mae=.1, early_grip=1.0):
    rows = []
    for i in range(17):
        rows.append({"episode_id": f"corr-ep-{i}", "timestep": 100 + i,
                     "source": CORRECTION, "metrics": metrics(early_mae if i < 2 else .07, early_grip)})
    for i in range(17):
        rows.append({"episode_id": f"anchor-ep-{i}", "timestep": i,
                     "source": ANCHOR, "metrics": metrics(anchor_mae)})
    return {"kind": "custom_cup_worker_train_fit_audit", "records_path": RECORDS,
            "checkpoint_files_unchanged": True, "train_worker_count": 34,
            "source_counts": {ANCHOR: 17, CORRECTION: 17},
            "overall": metrics(.1, .95, count=34),
            "by_source": {CORRECTION: metrics(corr_mae, .95, count=17),
                          ANCHOR: metrics(anchor_mae, .95, count=17)},
            "rows": rows}


def protocol():
    return {"records_path": RECORDS, "post_training_gate": {
        "correction_mae_max": .08, "anchor_mae_max": .13,
        "first_two_postfault_chunk_mae_max_each": .15,
        "first_two_postfault_gripper_agreement_min_each": .875}}


class WorkerFitGateTests(unittest.TestCase):
    def test_passes_all_declared_train_state_thresholds(self):
        result = evaluate_fit_gate(report(), protocol())
        self.assertTrue(result["passed"], result["failure_reasons"])
        self.assertEqual([row["physical_timestep"] for row in result["selected_postfault_rows"]], [100, 101])
        self.assertIn("does not establish physical efficacy", result["interpretation_limit"])

    def test_rejects_wrong_kind_path_and_checkpoint_mutation(self):
        item = report()
        item["kind"] = "other"
        item["records_path"] = "/other/records.jsonl"
        item["checkpoint_files_unchanged"] = False
        result = evaluate_fit_gate(item, protocol())
        self.assertFalse(result["passed"])
        self.assertIn("audit_kind", result["failure_reasons"])
        self.assertIn("records_path", result["failure_reasons"])
        self.assertIn("checkpoint_files_unchanged", result["failure_reasons"])

    def test_rejects_underfit_correction_anchor_or_early_chunk(self):
        result = evaluate_fit_gate(report(corr_mae=.09, anchor_mae=.14, early_mae=.16), protocol())
        self.assertFalse(result["passed"])
        self.assertIn("correction_mae_threshold", result["failure_reasons"])
        self.assertIn("anchor_mae_threshold", result["failure_reasons"])
        self.assertIn("earliest_postfault_row_1_chunk_mae_threshold", result["failure_reasons"])

    def test_rejects_early_chunk_gripper_miss(self):
        result = evaluate_fit_gate(report(early_grip=.75), protocol())
        self.assertFalse(result["passed"])
        self.assertIn("earliest_postfault_row_1_gripper_threshold", result["failure_reasons"])

    def test_rejects_duplicate_ids_and_nonfinite_metrics(self):
        item = report()
        item["rows"][1]["episode_id"] = item["rows"][0]["episode_id"]
        item["rows"][1]["timestep"] = item["rows"][0]["timestep"]
        item["overall"]["mae_all_8x7"] = float("nan")
        result = evaluate_fit_gate(item, protocol())
        self.assertFalse(result["passed"])
        self.assertIn("unique_correction_row_ids_and_physical_steps", result["failure_reasons"])
        self.assertIn("overall_finite_mae", result["failure_reasons"])


if __name__ == "__main__":
    unittest.main()
