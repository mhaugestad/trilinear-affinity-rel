import torch
from torch import nn


class TrilinearAffinityLoss(nn.Module):
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight),
            reduction="none",
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        text_mask: torch.Tensor,
        relation_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute the trilinear affinity loss.

        Args:
            logits (torch.Tensor): Predicted affinity logits of shape [B, M, N, N].
            targets (torch.Tensor): Ground truth affinity targets of shape [B, M, N, N].
            text_mask (torch.Tensor): Mask indicating valid text tokens of shape [B, N].

        Returns:
            torch.Tensor: Scalar loss value.
        """

        subject_mask = text_mask.unsqueeze(2)
        object_mask = text_mask.unsqueeze(1)

        pair_mask = subject_mask & object_mask

        loss_mask = pair_mask.unsqueeze(1)
        loss_mask = loss_mask.expand_as(logits)

        if relation_mask is not None:
            relation_counts = relation_mask.sum(dim=1)
            relation_positions = torch.arange(
                logits.shape[1],
                device=logits.device,
            ).unsqueeze(0)
            valid_relations = relation_positions < relation_counts.unsqueeze(1)
            loss_mask = loss_mask & valid_relations.unsqueeze(-1).unsqueeze(-1)

        cell_losses = self.bce(logits, targets.float())
        masked_losses = cell_losses * loss_mask

        return masked_losses.sum() / loss_mask.sum()