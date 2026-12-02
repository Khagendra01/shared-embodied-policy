import unittest
from sep.research_protocol import inspect_gates, contrast_status


class ResearchProtocolTests(unittest.TestCase):
    def test_empty_or_partial_evidence_never_opens_extensions(self):
        self.assertFalse(any(inspect_gates({}).values()))
        gates = inspect_gates({"custom_task": {"oracle_clean_success": True}})
        self.assertFalse(gates["custom_task_ready"])

    def test_dense_competence_does_not_imply_communication_utility(self):
        gates = inspect_gates({"shared_training": {"dense_control_competent": True},
                               "systems": {"latency_measured": True}})
        self.assertTrue(gates["adaptive_depth_eligible"])
        self.assertFalse(gates["latent_communication_eligible"])

    def test_wide_interval_is_inconclusive(self):
        self.assertEqual(contrast_status(.05, -.05, .20, .10), "inconclusive_more_evidence_needed")
        self.assertEqual(contrast_status(.15, .11, .20, .10), "useful_positive_effect")
