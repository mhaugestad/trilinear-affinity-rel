import argparse
import json
import os

import yaml
import lightning.pytorch as pl
from pathlib import Path
from datasets import load_dataset, load_from_disk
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


    dataset_name = config["dataset_name"]

    dataset_format = config.get("dataset_format", "huggingface")

    if dataset_format == "json":
        with open(dataset_name, "r") as dataset_file:
            raw_dataset = json.load(dataset_file)
        raw_dataset = {
            "train": raw_dataset,
            "val": raw_dataset,
            "test": raw_dataset,
        }
    elif dataset_format == "json_splits":
        raw_dataset = {}
        split_files = config["split_files"]
        for loader_split, file_name in split_files.items():
            with open(os.path.join(dataset_name, "json", file_name), "r") as dataset_file:
                raw_dataset[loader_split] = json.load(dataset_file)
    elif dataset_format == "huggingface":
        if Path(dataset_name).is_dir():
            raw_dataset = load_from_disk(dataset_name)
        else:
            raw_dataset = load_dataset(dataset_name)
    else:
        raise ValueError(f"Unknown dataset format: {dataset_format}")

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
        split_name = config[f"{split}_split"]
        if dataset_format == "json":
            split_name = split
        examples = raw_dataset[split_name]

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

    relation_schema_path = config["data"].get("relation_schema_path")
    relation_schema = (
        load_relation_schema(relation_schema_path)
        if relation_schema_path
        else {}
    )

    model, tokenizer = create_model_and_tokenizer(
        config["model"]
    )

    loaders = create_dataloaders(
        config["data"],
        tokenizer,
        relation_schema,
    )

    if config.get("initial_checkpoint"):
        pretrained = RelationExtractionModule.load_from_checkpoint(
            checkpoint_path=config["initial_checkpoint"],
            model=model,
            map_location="cpu",
        )
        module = RelationExtractionModule(
            model=pretrained.model,
            **config["training"],
        )
    else:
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

    if not config.get("no_test", False):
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