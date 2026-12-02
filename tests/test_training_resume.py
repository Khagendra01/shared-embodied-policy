import copy
import json
import random
import tempfile
from pathlib import Path
import unittest

import numpy as np

from sep.shared_training import BalancedSupervisorSampler
from sep.training_resume import (capture_rng_state, load_checkpoint, restore_rng_state,
                                 save_checkpoint)


def rows():
    return [{"episode_id": f"ep-{i}", "timestep": i, "role": "supervisor",
             "decision": decision, "source": source}
            for i, (decision, source) in enumerate([
                ("ACCEPT", "expert_collection"), ("ACCEPT", "replay"),
                ("REVISE", "expert_collection"), ("REVISE", "replay"),
                ("VERIFY", "expert_collection"), ("VERIFY", "replay")])]


class _TinySaveableModel:
    def __init__(self, module):
        self.module = module

    def save_pretrained(self, path):
        import torch
        path = Path(path)
        path.mkdir(parents=True)
        torch.save(self.module.state_dict(), path / "adapter.pt")


class TrainingResumeTests(unittest.TestCase):
    def _sampler(self, balance_sources):
        return BalancedSupervisorSampler(rows(), seed=11, balance_sources=balance_sources)

    def test_sampler_roundtrip_preserves_next_rows_in_both_modes(self):
        for balance_sources in (False, True):
            with self.subTest(balance_sources=balance_sources):
                first = self._sampler(balance_sources)
                for _ in range(9):
                    first.sample()
                state = first.state_dict()
                expected = [(r["episode_id"], r["timestep"]) for r in (first.sample() for _ in range(12))]
                resumed = self._sampler(balance_sources)
                resumed.load_state_dict(state)
                actual = [(r["episode_id"], r["timestep"]) for r in (resumed.sample() for _ in range(12))]
                self.assertEqual(actual, expected)

    @unittest.skipUnless(__import__("importlib").util.find_spec("torch"), "PyTorch is required")
    def test_atomic_checkpoint_restores_weights_optimizer_and_rng(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(2, 1)

        torch.manual_seed(3)
        model = Model()
        head = torch.nn.Linear(1, 1)
        prop = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()) +
                                      list(prop.parameters()), lr=0.01)
        loss = (model.linear(torch.ones(1, 2)) + head(torch.ones(1, 1)) +
                prop(torch.ones(1, 1))).sum()
        loss.backward()
        optimizer.step()
        local_rng = random.Random(17)
        sampler = self._sampler(True)
        sampler.sample()
        np.random.seed(21)
        random.seed(22)
        torch.manual_seed(23)
        rng = capture_rng_state(local_rng=local_rng, sampler=sampler,
                                torch_module=torch, numpy_module=np)
        state = {"completed_updates": 1, "optimizer_state": optimizer.state_dict(),
                 "rng_state": rng,
                 "weights": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        metadata = {"records_sha256": "abc", "seed": 7}
        callback_calls = []
        with tempfile.TemporaryDirectory() as temp:
            path = save_checkpoint(Path(temp) / "resume", 1, metadata, state,
                model=_TinySaveableModel(model), action_head=head, proprio_projector=prop,
                normalization={"key": {"low": [0.]}},
                checkpoint_commit=lambda: callback_calls.append(True))
            self.assertTrue((path / "COMPLETE").is_file())
            self.assertEqual(callback_calls, [True])
            _, loaded_meta, loaded = load_checkpoint(path, metadata, torch_module=torch)
            self.assertEqual(loaded_meta, metadata)
            self.assertEqual(loaded["optimizer_state"]["state"].keys(),
                             optimizer.state_dict()["state"].keys())
            model2 = Model()
            model2.load_state_dict(loaded["weights"])
            optimizer2 = torch.optim.AdamW(list(model2.parameters()) + list(head.parameters()) +
                                           list(prop.parameters()), lr=0.01)
            optimizer2.load_state_dict(loaded["optimizer_state"])
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, model2.state_dict()[key]))
            for key, value in optimizer.state_dict()["state"].items():
                for slot, tensor in value.items():
                    if torch.is_tensor(tensor):
                        self.assertTrue(torch.equal(tensor, optimizer2.state_dict()["state"][key][slot]))

            expected_torch = torch.rand(3)
            torch.manual_seed(999)
            resumed_sampler = self._sampler(True)
            restored_local_rng = random.Random(0)
            restore_rng_state(rng, local_rng=restored_local_rng, sampler=resumed_sampler,
                              torch_module=torch, numpy_module=np)
            self.assertTrue(torch.equal(torch.rand(3), expected_torch))
            self.assertEqual([resumed_sampler.sample()["episode_id"] for _ in range(6)],
                             [sampler.sample()["episode_id"] for _ in range(6)])

            with self.assertRaises(ValueError):
                load_checkpoint(path, {"records_sha256": "different", "seed": 7}, torch_module=torch)


if __name__ == "__main__":
    unittest.main()
