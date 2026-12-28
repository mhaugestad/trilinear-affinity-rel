import torch
from transformers import PreTrainedTokenizerFast
from .contracts import (
    Span,
    Relation,
    RelationPair,
    RelationQuery,
    Example,
    ProcessedExample,
)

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

        self.relation_prefix = self.build_relation_prefix(
            list(relation_schema.values())
        )

        self.rel_token_id = tokenizer.convert_tokens_to_ids("[REL]")

    def build_relation_prefix(
        self,
        descriptions: list[str],
    ) -> str:
        return " ".join(
            f"{description} [REL]"
            for description in descriptions
        )

    def __call__(self, example: Example) -> ProcessedExample:
        relation_queries = example.get("relations")

        if relation_queries and "description" in relation_queries[0]:
            descriptions = [
                query["description"]
                for query in relation_queries
            ]
            relation_prefix = self.build_relation_prefix(descriptions)
            relation_targets = relation_queries
        elif "relation_queries" in example:
            relation_queries = example["relation_queries"]
            descriptions = [
                query["description"]
                for query in relation_queries
            ]
            relation_prefix = self.build_relation_prefix(descriptions)
            relation_targets = relation_queries
        else:
            relation_prefix = self.relation_prefix
            relation_targets = None

        encoding = self.tokenize(
            example["text"],
            relation_prefix=relation_prefix,
        )

        token_mask, relation_mask = self.create_masks(encoding)

        offsets = self.extract_text_offsets(
            encoding, token_mask
        )

        if relation_targets is None:
            targets = self.create_targets(
                example["relations"], offsets
            )
        else:
            targets = self.create_relation_query_targets(
                relation_targets, offsets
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
            "offsets": offsets
        }

    def tokenize(
        self,
        text: str,
        relation_prefix: str | None = None,
    ):
        encoding = self.tokenizer(
                relation_prefix or self.relation_prefix,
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

    def create_relation_query_targets(
            self,
            relation_queries: list[RelationQuery],
            offsets: list[tuple[int, int]],
        ) -> torch.Tensor:

        num_relations = len(relation_queries)
        num_tokens = len(offsets)

        targets = torch.zeros(
            num_relations,
            num_tokens,
            num_tokens,
            dtype=torch.float32,
        )

        for relation_idx, query in enumerate(relation_queries):
            for pair in query["pairs"]:
                subject_indices = self.span_to_token_indices(
                    pair["subject"], offsets
                )
                object_indices = self.span_to_token_indices(
                    pair["object"], offsets
                )

                for i in subject_indices:
                    for j in object_indices:
                        targets[relation_idx, i, j] = 1.0

        return targets


def adapt_conll04_example(
    example: dict,
    relation_schema: dict[str, str],
) -> dict:
    pairs_by_relation = {
        label: []
        for label in relation_schema
    }

    for relation in example["relations"]:
        pairs_by_relation[relation["label"]].append({
            "subject": relation["subject"],
            "object": relation["object"],
        })

    return {
        "id": example["id"],
        "text": example["text"],
        "relation_queries": [
            {
                "description": description,
                "pairs": pairs_by_relation[label],
            }
            for label, description in relation_schema.items()
        ],
    }