import unittest

import torch

from lophd.objectives import compare, group_advantage, hindsight, policy_loss, synchronize


class TestReplay(unittest.TestCase):
    def test_groups(self):
        torch.testing.assert_close(
            group_advantage(torch.tensor([[0, 1], [1, 1]])), torch.tensor([[-1.0, 1.0], [0.0, 0.0]])
        )

    def test_score(self):
        current = torch.zeros(3, requires_grad=True)
        frozen = torch.tensor([-0.02, 0.0025, 0.02])
        score = hindsight(current, frozen)
        self.assertFalse(score.requires_grad)
        torch.testing.assert_close(score, torch.tensor([-1.0, 0.5, 1.0]))
        torch.testing.assert_close(
            hindsight(current, frozen, torch.tensor(-1.0)), torch.tensor([-2.0, -0.5, 0.0])
        )

    def test_clipping_and_mask(self):
        current = torch.tensor([-1.0, -1.0, -1.0], requires_grad=True)
        generated = torch.tensor([-2.0, -1.0, -1.0])
        loss = policy_loss(current, generated, torch.ones(3), torch.tensor([True, True, False]))
        loss.backward()
        torch.testing.assert_close(current.grad, torch.tensor([0.0, -0.5, 0.0]))
        self.assertAlmostEqual(loss.item(), -1.14, places=5)

    def test_direction(self):
        t, s = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        old_t, old_s = t.weight.clone(), s.weight.clone()
        synchronize(t, s, None, None, "never")
        torch.testing.assert_close(t.weight, old_t)
        synchronize(t, s, None, None, "keep")
        torch.testing.assert_close(t.weight, old_s)
        self.assertNotEqual(t.weight.data_ptr(), s.weight.data_ptr())
        self.assertEqual(compare(t.weight, s.weight)["kl_teacher_student"], 0.0)
        self.assertAlmostEqual(
            compare(torch.zeros(2), torch.zeros(2))["teacher_entropy"], 0.693147, 5
        )


class TestMemory(unittest.TestCase):
    def test_memory(self):
        t, s = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
        ot, os = (torch.optim.AdamW(m.parameters()) for m in (t, s))
        for m, opt, scale in [(t, ot, 1.0), (s, os, 2.0)]:
            m(torch.ones(2) * scale).sum().backward()
            opt.step()
        before = ot.state[t.weight]["exp_avg"].clone()
        synchronize(t, s, ot, os, "keep")
        torch.testing.assert_close(ot.state[t.weight]["exp_avg"], before)
        synchronize(t, s, ot, os, "copy")
        for k in ("exp_avg", "exp_avg_sq", "step"):
            a, b = ot.state[t.weight][k], os.state[s.weight][k]
            torch.testing.assert_close(a, b)
            self.assertNotEqual(a.data_ptr(), b.data_ptr())
