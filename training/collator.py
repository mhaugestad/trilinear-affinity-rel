import torch
from torch.nn.utils.rnn import pad_sequence

from training.contracts import Batch, ProcessedExample


class Collator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def pad_targets(
        self,
        examples: list[ProcessedExample],
    ) -> torch.Tensor:

        batch_size = len(examples)
        num_relations = max(
            example["targets"].shape[0]
            for example in examples
        )

        max_tokens = max(
            example["targets"].shape[-1]
            for example in examples
        )

        targets = torch.zeros(
            batch_size,
            num_relations,
            max_tokens,
            max_tokens,
            dtype=torch.float32,
        )

        for i, example in enumerate(examples):
            n = example["targets"].shape[-1]
            m = example["targets"].shape[0]

            targets[i, :m, :n, :n] = example["targets"]

        return targets

    def __call__(
        self,
        examples: list[ProcessedExample],
        ) -> Batch:

        return {
            "input_ids": pad_sequence(
                [ex["input_ids"] for ex in examples],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [ex["attention_mask"] for ex in examples],
                batch_first=True,
                padding_value=0,
            ),
            "token_mask": pad_sequence(
                [ex["token_mask"] for ex in examples],
                batch_first=True,
                padding_value=False,
            ),
            "relation_mask": pad_sequence(
                [ex["relation_mask"] for ex in examples],
                batch_first=True,
                padding_value=False,
            ),
            "targets": self.pad_targets(examples),
        }