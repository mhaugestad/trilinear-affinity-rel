import torch
import lightning.pytorch as pl

from src.model import TrilinearAffinityModel
from training.contracts import Batch
from training.loss import TrilinearAffinityLoss
from training.metrics import (
    create_metrics,
    prepare_metric_inputs,
)
from training.utils import create_text_mask


class RelationExtractionModule(pl.LightningModule):
    def __init__(
        self,
        model: TrilinearAffinityModel,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        pos_weight: float = 1.0,
        threshold: float = 0.5,
    ):
        super().__init__()

        self.save_hyperparameters(ignore=["model"])

        self.model = model
        self.loss_fn = TrilinearAffinityLoss(
            pos_weight=pos_weight,
        )

        self.val_metrics = create_metrics(threshold)
        self.test_metrics = create_metrics(threshold)

    def forward(self, batch: Batch) -> torch.Tensor:
        return self.model(batch)

    def shared_step(
        self,
        batch: Batch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        logits = self(batch)

        text_mask = create_text_mask(
            batch["token_mask"],
            num_tokens=logits.shape[-1],
        )

        loss = self.loss_fn(
            logits,
            batch["targets"],
            text_mask,
            batch["relation_mask"],
        )

        return loss, logits, text_mask

    def training_step(
        self,
        batch: Batch,
        batch_idx: int,
    ) -> torch.Tensor:

        loss, _, _ = self.shared_step(batch)

        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["input_ids"].shape[0],
        )

        return loss
    
    def validation_step(
        self,
        batch: Batch,
        batch_idx: int,
    ) -> None:

        loss, logits, text_mask = self.shared_step(batch)

        predictions, labels = prepare_metric_inputs(
            logits,
            batch["targets"],
            text_mask,
            batch["relation_mask"],
        )

        self.val_metrics.update(predictions, labels)

        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["input_ids"].shape[0],
        )

    def test_step(
        self,
        batch: Batch,
        batch_idx: int,
    ) -> None:

        loss, logits, text_mask = self.shared_step(batch)

        predictions, labels = prepare_metric_inputs(
            logits,
            batch["targets"],
            text_mask,
            batch["relation_mask"],
        )

        self.test_metrics.update(predictions, labels)

        self.log(
            "test_loss",
            loss,
            on_step=False,
            on_epoch=True,
            batch_size=batch["input_ids"].shape[0],
        )

    def on_test_epoch_end(self) -> None:

        results = self.test_metrics.compute()

        self.log_dict({
            f"test_{name}": value
            for name, value in results.items()
        })

        self.test_metrics.reset()

    def on_validation_epoch_end(self) -> None:

        results = self.val_metrics.compute()

        self.log_dict({
            f"val_{name}": value
            for name, value in results.items()
        })

        self.val_metrics.reset()

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )