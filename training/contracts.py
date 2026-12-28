from typing import  Annotated,TypedDict
import torch

class Span(TypedDict):
    start: int
    end: int

class Relation(TypedDict):
    subject: Span
    object: Span
    label: str


class RelationPair(TypedDict):
    subject: Span
    object: Span


class RelationQuery(TypedDict):
    description: str
    pairs: list[RelationPair]


class Example(TypedDict):
    """
    example = {
        "id": "001",
        "text": "John works for Microsoft.",
        "relations": [
            {
                "subject": {"start": 0, "end": 4},
                "object": {"start": 15, "end": 24},
                "label": "works_for",
            }
        ],
    }
    """
    id: str
    text: str
    relations: list[Relation]

relation_schema = {
    "works_for": "Person works for an organisation",
    "located_in": "Entity is located in a place",
    "founded_by": "Organisation was founded by a person",
}

class ProcessedExample(TypedDict):
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_mask: torch.Tensor
    relation_mask: torch.Tensor
    targets: torch.Tensor
    offsets: list[tuple[int, int]]

class Batch(TypedDict):
    """
    - B — batch size
    - L — combined sequence length
    - N — padded number of text tokens
    - M — padded number of relations
    """

    input_ids: Annotated[torch.Tensor, torch.long, "B, L"]
    attention_mask: Annotated[torch.Tensor, torch.long, "B, L"]
    token_mask: Annotated[torch.Tensor, torch.bool, "B, L"]
    relation_mask: Annotated[torch.Tensor, torch.bool, "B, L"]
    targets: Annotated[torch.Tensor, torch.float32, "B, M, N, N"]