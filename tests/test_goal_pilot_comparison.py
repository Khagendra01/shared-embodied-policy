import unittest

from sep.goal_pilot_comparison import CONDITIONS, VARIANTS, compare_goal_pilot


def fixture():
    training_dir = "/results/shared-train"
    gpu = "NVIDIA A10"
    summary = {
        "kind": "same_worker_goal_message_development_pilot",
        "training_dir": training_dir,
        "gpu_name": gpu,
        "same_runtime_across_goal_variants": True,
        "checkpoint_files_unchanged": True,
        "goal_variant_paths": {name: f"/results/pilot/{name}" for name in VARIANTS},
    }
    children = {}
    audits = {name: {"passed": True, "failures": [], "check_count": 20} for name in VARIANTS}
    modes = {"original_task": ("oracle_checkpoint", "original_task"),
             "regrasp_then_finish_v1": ("oracle_checkpoint", "regrasp_then_finish_v1"),
             "worker_only": ("worker_only", "original_task")}
    for variant in VARIANTS:
        actor_mode, goal_mode = modes[variant]
        episodes = []
        for condition in CONDITIONS:
            success = condition != "recoverable_slip" or variant != "worker_only"
            episode = {
                "mode": actor_mode, "condition": condition, "family": "train", "seed": 0,
                "camera_model": "orbit_external_v2", "actor_history_steps": 8, "num_images": 4,
                "initial_actor_proprio_sha256": f"hash-{condition}",
                "status": "success" if success else "stopped", "success": success,
                "bddl_success": success, "gripper_open": success,
                "terminal_verification": {"success": success, "steps": 20} if success else None,
                "recovery_success": success if condition == "recoverable_slip" else None,
                "fault_valid": condition == "recoverable_slip",
                "condition_valid": condition == "recoverable_slip",
                "fault_evaluator_labels": ({"held_before": True, "held_after": False,
                                              "fault_valid": True}
                                             if condition == "recoverable_slip" else None),
                "stop_reason": "success" if success else "physical_step_cap",
            }
            episodes.append(episode)
        children[variant] = {
            "training_dir": training_dir, "gpu_name": gpu, "artifact_path": summary["goal_variant_paths"][variant],
            "revision_goal_mode": goal_mode, "episodes": episodes,
        }
    return summary, children, audits


class GoalPilotComparisonTests(unittest.TestCase):
    def test_returns_paired_outcomes_and_marks_slip_failure(self):
        summary, children, audits = fixture()
        result = compare_goal_pilot(summary, children, audits)
        self.assertFalse(result["recovery_competence"])
        self.assertTrue(result["conditions"]["recoverable_slip"]["worker_only"]["success"] is False)
        self.assertEqual(len(result["inference_limits"]), 4)

    def test_rejects_mismatched_reset_hash(self):
        summary, children, audits = fixture()
        children["worker_only"]["episodes"][0]["initial_actor_proprio_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "initial proprio differs"):
            compare_goal_pilot(summary, children, audits)

    def test_requires_all_trace_audits_to_pass(self):
        summary, children, audits = fixture()
        audits["regrasp_then_finish_v1"] = {"passed": False, "failures": ["bad trace"]}
        with self.assertRaisesRegex(ValueError, "audit did not pass"):
            compare_goal_pilot(summary, children, audits)

    def test_rejects_invalid_slip_evaluator_flags(self):
        summary, children, audits = fixture()
        children["original_task"]["episodes"][1]["fault_evaluator_labels"]["held_after"] = True
        with self.assertRaisesRegex(ValueError, "evaluator labels are invalid"):
            compare_goal_pilot(summary, children, audits)


if __name__ == "__main__":
    unittest.main()
