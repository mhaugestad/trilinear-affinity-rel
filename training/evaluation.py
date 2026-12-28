from .contracts import Relation, ProcessedExample
from src.decoder import decode_relations
from typing import Callable
import numpy as np


def relation_key(relation: Relation) -> tuple:
    return (
        relation["label"],
        relation["subject"]["start"],
        relation["subject"]["end"],
        relation["object"]["start"],
        relation["object"]["end"],
    )


def evaluate_recovery(
    dataset,
    preprocessor,
    matrix_provider: Callable[
        [ProcessedExample], np.ndarray
    ] | None = None,
):

    tp = fp = fn = exact = 0
    failures = []

    relation_labels = list(preprocessor.relation_schema)

    for example in dataset:

        processed = preprocessor(example)

        if matrix_provider is None:
            matrices = processed["targets"].numpy()
        else:
            matrices = matrix_provider(processed)

        decoded = decode_relations(
            matrices,
            relation_labels,
            processed["offsets"],
        )

        gold = set(map(relation_key, example["relations"]))
        pred = set(map(relation_key, decoded))

        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)

        if gold == pred:
            exact += 1
        else:
            failures.append({
                "id": example["id"],
                "text": example["text"],
                "missing": sorted(gold - pred),
                "unexpected": sorted(pred - gold),
            })

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "examples": len(dataset),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": exact / len(dataset),
        "failures": failures,
    }