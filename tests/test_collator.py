import torch


def test_collator_padding(preprocessor, collator, examples):
    processed = [
        preprocessor(example)
        for example in examples[:2]
    ]

    batch = collator(processed)

    max_length = max(
        ex["input_ids"].shape[0]
        for ex in processed
    )

    assert batch["input_ids"].shape == (2, max_length)
    assert batch["attention_mask"].shape == (2, max_length)
    assert batch["token_mask"].shape == (2, max_length)
    assert batch["relation_mask"].shape == (2, max_length)

    assert batch["targets"].shape == (2, 2, 7, 7)

    for i, example in enumerate(processed):
        length = example["input_ids"].shape[0]
        n = example["targets"].shape[-1]

        assert torch.equal(
            batch["input_ids"][i, :length],
            example["input_ids"],
        )

        assert torch.equal(
            batch["targets"][i, :, :n, :n],
            example["targets"],
        )

        assert (
            batch["input_ids"][i, length:]
            == collator.pad_token_id
        ).all()

        assert not batch["attention_mask"][i, length:].any()
        assert not batch["token_mask"][i, length:].any()
        assert not batch["relation_mask"][i, length:].any()

        assert not batch["targets"][i, :, n:, :].any()
        assert not batch["targets"][i, :, :, n:].any()