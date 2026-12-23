import torch

from training.utils import create_text_mask, create_pair_mask


def test_create_text_mask():
    token_mask = torch.tensor([
        [False, False, True, True, True, False, False],
        [False, False, True, True, True, True, True],
    ])

    text_mask = create_text_mask(
        token_mask,
        num_tokens=5,
    )

    expected = torch.tensor([
        [True, True, True, False, False],
        [True, True, True, True, True],
    ])

    assert text_mask.dtype == torch.bool
    assert torch.equal(text_mask, expected)

def test_create_pair_mask():
    text_mask = torch.tensor([
        [True, True, False],
        [True, True, True],
    ])

    pair_mask = create_pair_mask(
        text_mask,
        num_relations=2,
    )

    expected = torch.tensor([
        [
            [True, True, False],
            [True, True, False],
            [False, False, False],
        ],
        [
            [True, True, True],
            [True, True, True],
            [True, True, True],
        ],
    ])

    assert pair_mask.shape == (2, 2, 3, 3)

    assert torch.equal(pair_mask[:, 0], expected)
    assert torch.equal(pair_mask[:, 1], expected)

    assert pair_mask.sum().item() == 26