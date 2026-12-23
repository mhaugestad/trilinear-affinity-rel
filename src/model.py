import torch
from torch import nn
from transformers import AutoModel

from torch.nn.utils.rnn import pad_sequence
from training.contracts import Batch

import torch
from torch import nn


class TrilinearAffinityModel(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        projection_dim: int = 128,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_dim = self.encoder.config.hidden_size

        self.subject_projection = nn.Linear(hidden_dim, projection_dim, bias=False)
        self.object_projection = nn.Linear(hidden_dim, projection_dim, bias=False)
        self.relation_projection = nn.Linear(hidden_dim, projection_dim, bias=False)


    def forward(self, batch: Batch):
        encoder_output = self.encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )

        hidden_states = encoder_output.last_hidden_state

        text_embeddings = self.extract_embeddings(
            hidden_states,
            batch["token_mask"],
        )

        relation_embeddings = self.extract_embeddings(
            hidden_states,
            batch["relation_mask"],
        )

        subject = self.subject_projection(text_embeddings) # [batch size, seq_len, projection_dim]
        object_ = self.object_projection(text_embeddings) # [batch size, seq_len, projection_dim]
        relation = self.relation_projection(relation_embeddings) # [batch size, seq_len, projection_dim]

        return self.compute_affinity(subject, object_, relation)

    def compute_affinity(
        self,
        subject: torch.Tensor,
        object_: torch.Tensor,
        relation: torch.Tensor,
    ) -> torch.Tensor:

        # Condition subjects on each relation
        subject_expanded = subject.unsqueeze(1)
        relation_expanded = relation.unsqueeze(2)

        conditioned_subject = subject_expanded * relation_expanded

        # Prepare objects for matrix multiplication
        object_transposed = object_.transpose(-2, -1)
        object_expanded = object_transposed.unsqueeze(1)

        # Compute relation-specific affinity matrices
        logits = conditioned_subject @ object_expanded

        # Normalize variance by the square root of the projection dimension
        # Standard deviation
        logits = logits / subject.shape[-1] ** 0.5 # [B, M, N, N]
        return logits

    def extract_embeddings(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
        ) -> torch.Tensor:

        selected_embeddings = []

        for embeddings, example_mask in zip(hidden_states, mask):
            selected = embeddings[example_mask]
            selected_embeddings.append(selected)

        return pad_sequence(
            selected_embeddings,
            batch_first=True,
            padding_value=0.0,
        )