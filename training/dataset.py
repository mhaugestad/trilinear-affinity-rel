from torch.utils.data import Dataset

from training.contracts import Example, ProcessedExample
from training.preprocessor import Preprocessor


class RelationExtractionDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        preprocessor: Preprocessor,
    ):
        self.examples = examples
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> ProcessedExample:
        example = self.examples[idx]
        return self.preprocessor(example)