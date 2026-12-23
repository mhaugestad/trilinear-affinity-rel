import torch
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryPrecision,
    BinaryRecall,
    BinaryF1Score,
    BinaryAveragePrecision,
)
from training.utils import create_pair_mask


def create_metrics(
    threshold: float = 0.5,
) -> MetricCollection:

    return MetricCollection({
        "precision": BinaryPrecision(threshold=threshold),
        "recall": BinaryRecall(threshold=threshold),
        "f1": BinaryF1Score(threshold=threshold),
        "ap": BinaryAveragePrecision(),
    })

def prepare_metric_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    text_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:

    pair_mask = create_pair_mask(
        text_mask,
        num_relations=logits.shape[1],
    )

    predictions = logits[pair_mask].sigmoid()
    labels = targets[pair_mask].long()

    return predictions, labels