import pytest

from transformers import AutoTokenizer

from training.preprocessor import Preprocessor
from training.collator import Collator
from src.model import TrilinearAffinityModel


@pytest.fixture(scope="session")
def tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased",
        use_fast=True,
    )

    tokenizer.add_special_tokens({
        "additional_special_tokens": ["[REL]"]
    })

    return tokenizer


@pytest.fixture
def relation_schema():
    return {
        "works_for": "Person works for an organisation",
        "located_in": "Entity is located in a place",
    }


@pytest.fixture
def preprocessor(tokenizer, relation_schema):
    return Preprocessor(
        tokenizer=tokenizer,
        relation_schema=relation_schema,
    )


@pytest.fixture
def collator(tokenizer):
    return Collator(
        pad_token_id=tokenizer.pad_token_id,
    )


@pytest.fixture
def model(tokenizer):
    model = TrilinearAffinityModel(
        encoder_name="distilbert-base-uncased",
        projection_dim=128,
    )

    model.encoder.resize_token_embeddings(len(tokenizer))

    return model

@pytest.fixture
def examples():
    return [
        {
            "id": "001",
            "text": "John works for Microsoft.",
            "relations": [
                {
                    "subject": {"start": 0, "end": 4},
                    "object": {"start": 15, "end": 24},
                    "label": "works_for",
                }
            ],
        },
        {
            "id": "002",
            "text": "John Smith works for Microsoft Corporation.",
            "relations": [
                {
                    "subject": {"start": 0, "end": 10},
                    "object": {"start": 21, "end": 42},
                    "label": "works_for",
                }
            ],
        },
        {
            "id": "003",
            "text": "John went for a walk.",
            "relations": [],
        },
    ]