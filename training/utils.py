import torch


def create_text_mask(
    token_mask: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:

    text_lengths = token_mask.sum(dim=1)

    positions = torch.arange(
            num_tokens,
            device=token_mask.device,
    )

    return positions.unsqueeze(0) < text_lengths.unsqueeze(1)

def create_pair_mask(
    text_mask: torch.Tensor,
    num_relations: int,
) -> torch.Tensor:

    subject_mask = text_mask.unsqueeze(2)
    object_mask = text_mask.unsqueeze(1)

    pair_mask = subject_mask & object_mask

    return pair_mask.unsqueeze(1).expand(
        -1, num_relations, -1, -1
    )