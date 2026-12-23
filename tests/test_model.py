import torch
from pytest import fixture
from unittest.mock import patch

def test_affinity_all_ones(model):
    subject = torch.ones(2, 4, 3)
    object_ = torch.ones(2, 4, 3)
    relation = torch.ones(2, 5, 3)

    logits = model.compute_affinity(
        subject, object_, relation
    )

    assert logits.shape == (2, 5, 4, 4)

    expected = torch.full_like(logits, 3 ** 0.5)

    assert torch.allclose(logits, expected)


def test_relation_conditioning(model):
    subject = torch.tensor([[
        [1., 2.],
        [3., 4.],
    ]])

    object_ = torch.tensor([[
        [2., 1.],
        [1., 3.],
    ]])

    relation = torch.tensor([[
        [1., 0.],
        [0., 1.],
    ]])

    logits = model.compute_affinity(
        subject, object_, relation
    )

    expected = torch.tensor([[
        [
            [2., 1.],
            [6., 3.],
        ],
        [
            [2., 6.],
            [4., 12.],
        ],
    ]]) / (2 ** 0.5)

    assert logits.shape == (1, 2, 2, 2)
    assert torch.allclose(logits, expected)