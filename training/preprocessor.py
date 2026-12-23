import torch
from transformers import PreTrainedTokenizerFast
from .contracts import Span, Relation, Example, ProcessedExample

class Preprocessor:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        relation_schema: dict[str, str],
        max_length: int = 512,
        ):
        self.tokenizer = tokenizer
        self.relation_schema = relation_schema
        self.max_length = max_length

        self.relation_to_idx = {
            label: idx
            for idx, label in enumerate(relation_schema)
        }

        self.relation_prefix = " ".join(
            f"{description} [REL]"
            for description in relation_schema.values()
        )

        self.rel_token_id = tokenizer.convert_tokens_to_ids("[REL]")

    def __call__(self, example: Example) -> ProcessedExample:

        encoding = self.tokenize(example["text"])

        token_mask, relation_mask = self.create_masks(encoding)

        offsets = self.extract_text_offsets(
            encoding, token_mask
        )

        targets = self.create_targets(
            example["relations"], offsets
        )

        return {
            "input_ids": torch.tensor(
                encoding["input_ids"], dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                encoding["attention_mask"], dtype=torch.long
            ),
            "token_mask": token_mask,
            "relation_mask": relation_mask,
            "targets": targets,
        }

    def tokenize(self, text: str):
        encoding = self.tokenizer(
                self.relation_prefix,
                text,
                add_special_tokens=True,
                return_offsets_mapping=True,
                truncation=False,
                padding=False,
            )

        if len(encoding["input_ids"]) > self.max_length:
            raise ValueError(
                    "Encoded input exceeds maximum sequence length."
            )

        return encoding

    def create_masks(self, encoding):
        input_ids = torch.tensor(
                encoding["input_ids"],
                dtype=torch.long,
            )

        sequence_ids = encoding.sequence_ids()

        token_mask = torch.tensor(
                [seq_id == 1 for seq_id in sequence_ids],
                dtype=torch.bool,
            )

        prefix_mask = torch.tensor(
                [seq_id == 0 for seq_id in sequence_ids],
                dtype=torch.bool,
            )

        relation_mask = (
                (input_ids == self.rel_token_id) & prefix_mask
            )

        return token_mask, relation_mask

    def extract_text_offsets(
            self,
            encoding,
            token_mask: torch.Tensor,
        ) -> list[tuple[int, int]]:

        return [
            offset
            for offset, is_text in zip(
                encoding["offset_mapping"],
                token_mask.tolist(),
            )
            if is_text
        ]

    def span_to_token_indices(
        self,
        span: Span,
        offsets: list[tuple[int, int]],
        ) -> list[int]:

        indices = [
            idx
            for idx, (start, end) in enumerate(offsets)
            if start < span["end"] and end > span["start"]
        ]

        if not indices:
            raise ValueError(
                f"Could not map span {span} to tokens."
            )

        return indices

    def create_targets(
            self,
            relations: list[Relation],
            offsets: list[tuple[int, int]],
        ) -> torch.Tensor:

        num_relations = len(self.relation_schema)
        num_tokens = len(offsets)

        targets = torch.zeros(
                num_relations,
                num_tokens,
                num_tokens,
                dtype=torch.float32,
            )

        for relation in relations:
            relation_idx = self.relation_to_idx[relation["label"]]

            subject_indices = self.span_to_token_indices(
                    relation["subject"], offsets
                )

            object_indices = self.span_to_token_indices(
                    relation["object"], offsets
                )

            for i in subject_indices:
                for j in object_indices:
                    targets[relation_idx, i, j] = 1.0

        return targets