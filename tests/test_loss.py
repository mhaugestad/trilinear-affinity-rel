import math
import torch

from training.loss import TrilinearAffinityLoss


def test_masked_loss():
    loss_fn = TrilinearAffinityLoss(pos_weight=1.0)

    logits = torch.zeros(1, 2, 3, 3)
    targets = torch.zeros_like(logits)

    text_mask = torch.tensor([
        [True, True, False],
    ])

    original_loss = loss_fn(
        logits, targets, text_mask
    )

    modified_logits = logits.clone()

    modified_logits[:, :, 2, :] = 100.0
    modified_logits[:, :, :, 2] = 100.0

    modified_loss = loss_fn(
        modified_logits, targets, text_mask
    )

    assert torch.allclose(original_loss, modified_loss)

    expected = torch.tensor(math.log(2))

    assert torch.allclose(original_loss, expected)


def test_masked_loss_gradients():
    loss_fn = TrilinearAffinityLoss()

    logits = torch.zeros(
        1, 2, 3, 3,
        requires_grad=True,
    )

    targets = torch.zeros_like(logits)

    text_mask = torch.tensor([
        [True, True, False],
    ])

    loss = loss_fn(logits, targets, text_mask)
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    assert (logits.grad[:, :, 2, :] == 0).all()
    assert (logits.grad[:, :, :, 2] == 0).all()

    assert (logits.grad[:, :, :2, :2] != 0).all()

def test_positive_weighting():
    logits = torch.zeros(1, 1, 2, 2)

    targets = torch.tensor([[[[
        1., 0.,
    ], [
        0., 0.,
    ]]]])

    text_mask = torch.tensor([
        [True, True],
    ])

    unweighted_loss = TrilinearAffinityLoss(
        pos_weight=1.0
    )

    weighted_loss = TrilinearAffinityLoss(
        pos_weight=3.0
    )

    loss_a = unweighted_loss(
        logits, targets, text_mask
    )

    loss_b = weighted_loss(
        logits, targets, text_mask
    )

    expected_a = torch.tensor(math.log(2))
    expected_b = torch.tensor(1.5 * math.log(2))

    assert torch.allclose(loss_a, expected_a)
    assert torch.allclose(loss_b, expected_b)


def test_relation_padding_is_masked():
    loss_fn = TrilinearAffinityLoss(pos_weight=1.0)
    logits = torch.zeros(1, 3, 2, 2)
    targets = torch.zeros_like(logits)
    text_mask = torch.tensor([[True, True]])
    relation_mask = torch.tensor([[True, True, False, False]])

    loss = loss_fn(logits, targets, text_mask, relation_mask)

    assert torch.allclose(loss, torch.tensor(math.log(2)))