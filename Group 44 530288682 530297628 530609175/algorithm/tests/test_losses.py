"""Loss identities and row-oriented noise-matrix checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from losses import ClassificationLoss, validate_transition  # noqa: E402


class ClassificationLossTests(unittest.TestCase):
    def test_identity_transition_equals_ce_in_value_and_gradient(self) -> None:
        labels = torch.tensor([0, 2, 1], dtype=torch.long)
        logits = torch.tensor(
            [[1.2, -0.4, 0.5], [-0.8, 0.7, 1.1], [0.2, -0.3, 0.9]],
            dtype=torch.float64,
            requires_grad=True,
        )
        ce = F.cross_entropy(logits, labels)
        ce_grad = torch.autograd.grad(ce, logits, retain_graph=True)[0]
        corrected = ClassificationLoss("forward", np.eye(3))(logits, labels)
        corrected_grad = torch.autograd.grad(corrected, logits)[0]
        self.assertTrue(torch.allclose(corrected, ce, atol=1e-7))
        self.assertTrue(torch.allclose(corrected_grad, ce_grad, atol=1e-7))

    def test_cyclic_noise_maps_true_zero_to_observed_one(self) -> None:
        # T[0,1]=1. With observed class 1, forward CE must equal CE for
        # latent class 0, including its logit gradient.
        cyclic = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32)
        logits = torch.tensor([[1.8, 0.4, -0.7]], requires_grad=True)
        observed = torch.tensor([1])
        corrected = ClassificationLoss("forward", cyclic)(logits, observed)
        expected = F.cross_entropy(logits, torch.tensor([0]))
        grad_corrected = torch.autograd.grad(corrected, logits, retain_graph=True)[0]
        grad_expected = torch.autograd.grad(expected, logits)[0]
        self.assertTrue(torch.allclose(corrected, expected, atol=1e-7))
        self.assertTrue(torch.allclose(grad_corrected, grad_expected, atol=1e-7))
        transformed = logits.softmax(dim=1) @ torch.as_tensor(cyclic)
        self.assertTrue(torch.allclose(transformed.sum(dim=1), torch.ones(1)))
        self.assertTrue(torch.allclose(transformed[:, 1], logits.softmax(dim=1)[:, 0]))

    def test_gce_logit_gradient_is_ce_gradient_times_observed_probability_to_q(self) -> None:
        q = 0.7
        logits = torch.tensor([[0.4, -0.2, 1.3]], dtype=torch.float64, requires_grad=True)
        label = torch.tensor([1])
        ce_grad = torch.autograd.grad(F.cross_entropy(logits, label), logits, retain_graph=True)[0]
        gce = ClassificationLoss("gce", gce_q=q)(logits, label)
        gce_grad = torch.autograd.grad(gce, logits)[0]
        weight = logits.softmax(dim=1)[0, label[0]].detach().pow(q)
        self.assertTrue(torch.allclose(gce_grad, weight * ce_grad, atol=1e-10))
        self.assertGreater(gce.item(), 0)
        self.assertLess(gce.item(), 1 / q)

    def test_transition_validation_and_required_forward_matrix(self) -> None:
        for invalid in (
            np.eye(2),
            np.array([[1, 0, 0], [0, 1, 0], [0.2, 0.2, 0.2]]),
            np.array([[1, 0, 0], [0, -0.1, 1.1], [0, 0, 1]]),
        ):
            with self.subTest(matrix=invalid), self.assertRaises(ValueError):
                validate_transition(invalid)
        with self.assertRaises(ValueError):
            ClassificationLoss("forward")


if __name__ == "__main__":
    unittest.main()
