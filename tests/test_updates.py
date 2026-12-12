"""Compare prompt microbatches with a single full-batch backward pass on CPU."""

import copy
import unittest
from types import SimpleNamespace

import torch
from transformers import BatchEncoding

from lophd.objectives import hindsight, policy_loss
from lophd.rollouts import log_probs
from lophd.updates import update


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(25).reshape(5, 5).float() / 25)
        self.batch_sizes = []

    def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
        self.batch_sizes.append(len(input_ids))
        prefix = (input_ids * attention_mask).cumsum(1) % len(self.table)
        return SimpleNamespace(logits=self.table[prefix[:, -logits_to_keep:]])


class TestUpdates(unittest.TestCase):
    def test_full_batch_equivalence(self):
        batch = BatchEncoding(
            {
                "input_ids": torch.tensor([[0, 1], [2, 3], [1, 4]]),
                "attention_mask": torch.tensor([[0, 1], [1, 1], [1, 1]]),
            }
        )
        response = torch.arange(18).reshape(6, 3) % 5
        valid = torch.arange(3) < torch.tensor([1, 1, 2, 3, 1, 3])[:, None]
        outcome = torch.tensor([[1.0], [-1.0], [-1.0], [1.0], [1.0], [-1.0]])
        for replay in (False, True):
            reference = TinyModel()
            initial = copy.deepcopy(reference)
            optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
            current = log_probs(reference, batch, response)
            generated = current.detach() + torch.tensor([0.0, -0.5, 0.5])
            teacher = copy.deepcopy(initial) if replay else None
            with torch.no_grad():
                if replay:
                    teacher.table[:, 0].add_(0.01)
                    teacher.table[:, 1].sub_(0.002)
                    frozen = log_probs(teacher, batch, response)
            advantage = hindsight(current, frozen) if replay else outcome
            policy_loss(current, generated, advantage, valid).backward()
            norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
            optimizer.step()

            for size, expected in [(1, [2, 2, 2]), (2, [4, 2]), (4, [6])]:
                with self.subTest(replay=replay, microbatch_size=size):
                    model = copy.deepcopy(initial)
                    opt = torch.optim.SGD(model.parameters(), lr=0.1)
                    if replay:
                        teacher.batch_sizes.clear()
                    actual = update(
                        model,
                        opt,
                        batch,
                        response,
                        generated,
                        valid,
                        outcome,
                        teacher,
                        microbatch_size=size,
                    )
                    if replay:
                        self.assertEqual(teacher.batch_sizes, expected)
                        self.assertIsNone(teacher.table.grad)
                    self.assertEqual(model.batch_sizes, expected)
                    self.assertAlmostEqual(actual, norm.item(), places=6)
                    torch.testing.assert_close(model.table.grad, reference.table.grad)
                    torch.testing.assert_close(model.table, reference.table)
