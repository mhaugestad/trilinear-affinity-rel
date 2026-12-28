import torch
from training.preprocessor import adapt_conll04_example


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


def test_dynamic_relation_queries(preprocessor, examples):
    example = {
        "id": "dynamic",
        "text": "John works for Microsoft.",
        "relations": [
            {
                "description": "Person works for an organization",
                "pairs": [{
                    "subject": {"start": 0, "end": 4},
                    "object": {"start": 15, "end": 24},
                }],
            },
            {
                "description": "Entity is located in a place",
                "pairs": [],
            },
        ],
    }

    processed = preprocessor(example)

    assert processed["targets"].shape == (2, 5, 5)
    assert processed["relation_mask"].sum().item() == 2
    assert processed["targets"][0, 0, 3] == 1
    assert processed["targets"][1].count_nonzero().item() == 0


def test_conll_adapter_preserves_fixed_contract(tokenizer):
    from training.preprocessor import Preprocessor

    relation_schema = {
        "Live_In": "A person lives in a location.",
        "OrgBased_In": "An organization is based in a location.",
        "Work_For": "A person works for an organization.",
        "Located_In": "A location is located within another location.",
        "Kill": "A person kills another person.",
    }
    example = {
        "id": "1",
        "text": "John works for Microsoft.",
        "relations": [{
            "subject": {"start": 0, "end": 4},
            "object": {"start": 15, "end": 24},
            "label": "Work_For",
        }],
    }

    legacy = Preprocessor(tokenizer, relation_schema)(example)
    adapted_example = adapt_conll04_example(example, relation_schema)
    adapted = Preprocessor(tokenizer, relation_schema)(adapted_example)

    assert torch.equal(legacy["input_ids"], adapted["input_ids"])
    assert torch.equal(legacy["attention_mask"], adapted["attention_mask"])
    assert torch.equal(legacy["token_mask"], adapted["token_mask"])
    assert torch.equal(legacy["relation_mask"], adapted["relation_mask"])
    assert torch.equal(legacy["targets"], adapted["targets"])