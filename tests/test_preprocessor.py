import torch


def test_preprocessor_masks(preprocessor, examples):
    processed = preprocessor(examples[0])

    input_ids = processed["input_ids"]
    token_mask = processed["token_mask"]
    relation_mask = processed["relation_mask"]
    attention_mask = processed["attention_mask"]

    assert input_ids.shape == token_mask.shape
    assert input_ids.shape == relation_mask.shape
    assert input_ids.shape == attention_mask.shape

    assert token_mask.dtype == torch.bool
    assert relation_mask.dtype == torch.bool

    assert relation_mask.sum().item() == 2
    assert token_mask.sum().item() == 5

    assert not (token_mask & relation_mask).any()
    assert attention_mask.all()

    assert (
        input_ids[relation_mask] == preprocessor.rel_token_id
    ).all()

def test_single_token_targets(preprocessor, examples):
    processed = preprocessor(examples[0])

    targets = processed["targets"]

    expected = torch.zeros(2, 5, 5)
    expected[0, 0, 3] = 1.0

    assert targets.shape == (2, 5, 5)
    assert torch.equal(targets, expected)


def test_multi_token_targets(preprocessor, examples):
    processed = preprocessor(examples[1])

    targets = processed["targets"]

    expected = torch.zeros(2, 7, 7)
    expected[0, 0:2, 4:6] = 1.0

    assert targets.shape == (2, 7, 7)
    assert torch.equal(targets, expected)

def test_negative_example(preprocessor, examples):
    processed = preprocessor(examples[2])

    targets = processed["targets"]
    num_tokens = processed["token_mask"].sum().item()

    assert targets.shape == (2, num_tokens, num_tokens)
    assert torch.count_nonzero(targets).item() == 0