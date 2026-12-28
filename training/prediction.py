import torch
import numpy as np

from training.contracts import ProcessedExample
from training.collator import Collator
from training.module import RelationExtractionModule


@torch.inference_mode()
def predict_matrices(
    module: RelationExtractionModule,
    processed: ProcessedExample,
    collator: Collator,
    threshold: float = 0.5,
) -> np.ndarray:

    batch = collator([processed])

    batch = {
        key: value.to(module.device)
        for key, value in batch.items()
    }

    logits = module(batch)[0]

    probabilities = logits.sigmoid()

    matrices = probabilities >= threshold

    return matrices.cpu().numpy()