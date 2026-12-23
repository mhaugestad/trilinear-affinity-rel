import torch

from torch.utils.data import DataLoader

from training.dataset import RelationExtractionDataset
from training.loss import TrilinearAffinityLoss
from training.utils import create_text_mask
from training.metrics import prepare_metric_inputs


def test_forward_pass(
    model, preprocessor, collator, examples
):
    dataset = RelationExtractionDataset(
        examples=examples,
        preprocessor=preprocessor,
    )

    loader = DataLoader(
        dataset,
        batch_size=3,
        collate_fn=collator,
    )

    batch = next(iter(loader))

    model.eval()

    with torch.no_grad():
        logits = model(batch)

    assert logits.shape == batch["targets"].shape
    assert logits.shape == (3, 2, 7, 7)
    assert torch.isfinite(logits).all()

def test_backward_pass(
    model, preprocessor, collator, examples
):
    batch = collator([
        preprocessor(example)
        for example in examples
    ])

    model.train()
    model.zero_grad()

    logits = model(batch)

    text_mask = create_text_mask(
        batch["token_mask"],
        num_tokens=logits.shape[-1],
    )

    loss_fn = TrilinearAffinityLoss()

    loss = loss_fn(
        logits,
        batch["targets"],
        text_mask,
    )

    assert torch.isfinite(loss)

    loss.backward()

    projections = [
        model.subject_projection,
        model.object_projection,
        model.relation_projection,
    ]

    for projection in projections:
        grad = projection.weight.grad

        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0

    encoder_gradients = [
        param.grad
        for param in model.encoder.parameters()
        if param.grad is not None
    ]

    assert encoder_gradients

    assert all(
        torch.isfinite(grad).all()
        for grad in encoder_gradients
    )

    assert any(
        grad.abs().sum() > 0
        for grad in encoder_gradients
    )

import pytest
import lightning.pytorch as pl

from training.module import RelationExtractionModule
from training.metrics import create_metrics


@pytest.mark.slow
def test_tiny_dataset_overfit(
    model, preprocessor, collator, examples
):
    pl.seed_everything(42, workers=True)

    dataset = RelationExtractionDataset(
        examples=examples,
        preprocessor=preprocessor,
    )

    loader = DataLoader(
        dataset,
        batch_size=len(examples),
        shuffle=False,
        collate_fn=collator,
    )

    module = RelationExtractionModule(
        model=model,
        learning_rate=1e-4,
        weight_decay=0.0,
        pos_weight=10.0,
    )

    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )

    trainer.fit(
        module,
        train_dataloaders=loader,
        val_dataloaders=loader,
    )

    batch = next(iter(loader))

    model.eval()

    with torch.no_grad():
        logits = model(batch)

        text_mask = create_text_mask(
            batch["token_mask"],
            num_tokens=logits.shape[-1],
        )

        predictions, labels = prepare_metric_inputs(
            logits,
            batch["targets"],
            text_mask,
        )

    metrics = create_metrics()
    results = metrics(predictions, labels)

    assert results["precision"] > 0.95
    assert results["recall"] > 0.95
    assert results["f1"] > 0.95
    assert results["ap"] > 0.99