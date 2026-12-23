import argparse
import json

import yaml
import lightning.pytorch as pl

from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from src.model import TrilinearAffinityModel
from training.preprocessor import Preprocessor
from training.dataset import RelationExtractionDataset
from training.collator import Collator
from training.module import RelationExtractionModule


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_relation_schema(path: str) -> dict[str, str]:
    with open(path) as f:
        return json.load(f)

def create_model_and_tokenizer(config: dict):

    tokenizer = AutoTokenizer.from_pretrained(
        config["encoder_name"],
        use_fast=True,
    )

    tokenizer.add_special_tokens({
        "additional_special_tokens": ["[REL]"]
    })

    model = TrilinearAffinityModel(
        encoder_name=config["encoder_name"],
        projection_dim=config["projection_dim"],
    )

    model.encoder.resize_token_embeddings(len(tokenizer))

    return model, tokenizer

def create_dataloaders(
    config: dict,
    tokenizer,
    relation_schema: dict[str, str],
):

    raw_dataset = load_dataset(config["dataset_name"])

    preprocessor = Preprocessor(
        tokenizer=tokenizer,
        relation_schema=relation_schema,
        max_length=config["max_length"],
    )

    collator = Collator(
        pad_token_id=tokenizer.pad_token_id,
    )

    loaders = {}

    for split in ["train", "val", "test"]:

        examples = raw_dataset[config[f"{split}_split"]]

        dataset = RelationExtractionDataset(
            examples=examples,
            preprocessor=preprocessor,
        )

        loaders[split] = DataLoader(
            dataset,
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            shuffle=(split == "train"),
            collate_fn=collator,
        )

    return loaders

def train(config: dict):

    pl.seed_everything(
        config["seed"],
        workers=True,
    )

    relation_schema = load_relation_schema(
        config["data"]["relation_schema_path"]
    )

    model, tokenizer = create_model_and_tokenizer(
        config["model"]
    )

    loaders = create_dataloaders(
        config["data"],
        tokenizer,
        relation_schema,
    )

    module = RelationExtractionModule(
        model=model,
        **config["training"],
    )

    checkpoint = ModelCheckpoint(
        **config["checkpoint"]
    )

    logger = CSVLogger(
        **config["logging"]
    )

    trainer = pl.Trainer(
        **config["trainer"],
        callbacks=[checkpoint],
        logger=logger,
    )

    trainer.fit(
        module,
        train_dataloaders=loaders["train"],
        val_dataloaders=loaders["val"],
    )

    trainer.test(
        module,
        dataloaders=loaders["test"],
        ckpt_path="best",
    )

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="training/config.yaml",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    train(config)