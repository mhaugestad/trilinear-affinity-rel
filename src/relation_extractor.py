import json
from pathlib import Path
from typing import Iterable

import lightning.pytorch as pl
import torch
from huggingface_hub import snapshot_download
from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.decoder import decode_relations
from src.model import TrilinearAffinityModel
from training.collator import Collator
from training.dataset import RelationExtractionDataset
from training.module import RelationExtractionModule
from training.preprocessor import Preprocessor


class RelationExtractor:
    def __init__(
        self,
        model: TrilinearAffinityModel,
        tokenizer,
        model_config: dict,
        training_config: dict | None = None,
        device: str | torch.device | None = None,
    ):
        self.tokenizer = tokenizer
        self.model_config = dict(model_config)
        self.training_config = dict(training_config or {})
        self.model = model
        self.preprocessor = Preprocessor(
            tokenizer,
            relation_schema={},
            max_length=int(model_config.get("max_length", 512)),
        )
        self.collator = Collator(tokenizer.pad_token_id)

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        device: str | torch.device | None = None,
    ) -> "RelationExtractor":
        path_str = str(path)
        if not Path(path_str).exists() and "/" in path_str:
            path = Path(snapshot_download(
                repo_id=path_str,
                repo_type="model",
            ))
        else:
            path = Path(path_str)

        if path.is_file():
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
            state_dict = checkpoint["state_dict"]
            projection_key = "model.subject_projection.weight"
            projection_dim = int(state_dict[projection_key].shape[0])
            encoder_name = "distilbert-base-uncased"
            tokenizer = AutoTokenizer.from_pretrained(encoder_name)
            tokenizer.add_special_tokens({
                "additional_special_tokens": ["[REL]"]
            })
            model = TrilinearAffinityModel(
                encoder_name=encoder_name,
                projection_dim=projection_dim,
            )
            model.encoder.resize_token_embeddings(len(tokenizer))
            module = RelationExtractionModule.load_from_checkpoint(
                checkpoint_path=str(path),
                model=model,
                map_location="cpu",
            )
            model = module.model
            model_config = {
                "encoder_name": encoder_name,
                "projection_dim": projection_dim,
                "max_length": 512,
            }
            return cls(model, tokenizer, model_config, device=device)

        config_path = path / "config.json"
        tokenizer = AutoTokenizer.from_pretrained(
            path,
            use_fast=True,
        )
        with open(config_path, "r") as config_file:
            config = json.load(config_file)

        model_config = config["model"]
        model = TrilinearAffinityModel(
            encoder_name=model_config["encoder_name"],
            projection_dim=model_config["projection_dim"],
        )
        model.encoder.resize_token_embeddings(len(tokenizer))
        safetensors_path = path / "model.safetensors"
        if safetensors_path.exists():
            from safetensors.torch import load_file
            state_dict = load_file(safetensors_path, device="cpu")
        else:
            state_dict = torch.load(
                path / "pytorch_model.bin",
                map_location="cpu",
                weights_only=True,
            )
        model.load_state_dict(state_dict)

        return cls(
            model,
            tokenizer,
            model_config,
            training_config=config.get("training"),
            device=device,
        )

    @torch.inference_mode()
    def predict(
        self,
        text: str,
        relations: Iterable[str],
        threshold: float = 0.5,
    ) -> list[dict]:
        descriptions = list(relations)
        example = {
            "id": "public-predict",
            "text": text,
            "relations": [
                {
                    "description": description,
                    "pairs": [],
                }
                for description in descriptions
            ],
        }
        processed = self.preprocessor(example)
        batch = self.collator([processed])
        batch = {
            key: value.to(self.device)
            for key, value in batch.items()
        }

        logits = self.model(batch)[0]
        matrices = (logits.sigmoid() >= threshold).cpu().numpy()
        decoded = decode_relations(
            matrices,
            descriptions,
            processed["offsets"],
        )

        output = []
        for relation in decoded:
            subject = relation["subject"]
            object_ = relation["object"]
            output.append({
                "relation": relation["label"],
                "subject": {
                    "text": text[subject["start"]:subject["end"]],
                    "start": subject["start"],
                    "end": subject["end"],
                },
                "object": {
                    "text": text[object_["start"]:object_["end"]],
                    "start": object_["start"],
                    "end": object_["end"],
                },
            })
        return output

    def fit(
        self,
        train_dataset,
        val_dataset,
        config=None,
    ) -> "RelationExtractor":
        if config is None:
            config = self.training_config
        elif isinstance(config, (str, Path)):
            import yaml
            with open(config, "r") as config_file:
                config = yaml.safe_load(config_file)

        if config.get("seed") is not None:
            pl.seed_everything(
                int(config["seed"]),
                workers=True,
            )

        training = dict(config.get("training", config))
        trainer_config = dict(config.get("trainer", {}))
        logging_config = dict(config.get("logging", {}))
        checkpoint_config = dict(config.get("checkpoint", {}))
        data_config = dict(config.get("data", {}))

        batch_size = int(
            data_config.pop("batch_size", training.pop("batch_size", 16))
        )
        learning_rate = float(training.pop("learning_rate", 2e-5))
        weight_decay = float(training.pop("weight_decay", 0.01))
        pos_weight = float(training.pop("pos_weight", 1.0))
        threshold = float(training.pop("threshold", 0.5))
        max_length = int(self.model_config.get("max_length", 512))
        num_workers = int(
            data_config.pop("num_workers", training.pop("num_workers", 0))
        )

        train_examples = (
            list(train_dataset)
            if not isinstance(train_dataset, HFDataset)
            else [dict(row) for row in train_dataset]
        )
        val_examples = (
            list(val_dataset)
            if not isinstance(val_dataset, HFDataset)
            else [dict(row) for row in val_dataset]
        )

        train_data = RelationExtractionDataset(
            train_examples,
            self.preprocessor,
        )
        val_data = RelationExtractionDataset(
            val_examples,
            self.preprocessor,
        )
        train_loader = DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=self.collator,
        )
        val_loader = DataLoader(
            val_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=self.collator,
        )

        module = RelationExtractionModule(
            model=self.model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            pos_weight=pos_weight,
            threshold=threshold,
        )

        checkpoint_config.setdefault("dirpath", ".relation_extractor_checkpoints")
        checkpoint_config.setdefault("monitor", "val_f1")
        checkpoint_config.setdefault("mode", "max")
        checkpoint_config.setdefault("save_top_k", 1)
        checkpoint_config.setdefault("save_last", True)
        checkpoint = pl.callbacks.ModelCheckpoint(**checkpoint_config)

        trainer_kwargs = dict(trainer_config)
        trainer_kwargs.setdefault("accelerator", "auto")
        trainer_kwargs.setdefault("devices", 1)
        trainer_kwargs.setdefault("logger", False)
        trainer_kwargs.setdefault("enable_checkpointing", True)
        trainer_kwargs.setdefault("no_test", True)
        trainer_kwargs.pop("no_test", None)

        trainer = pl.Trainer(
            callbacks=[checkpoint],
            **trainer_kwargs,
        )
        trainer.fit(
            module,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )

        best_path = checkpoint.best_model_path
        if best_path:
            checkpoint_state = torch.load(
                best_path,
                map_location="cpu",
                weights_only=False,
            )
            model_state = {
                key.removeprefix("model."): value
                for key, value in checkpoint_state["state_dict"].items()
                if key.startswith("model.")
            }
            self.model.load_state_dict(model_state)

        self.model.to(self.device)
        self.model.eval()
        self.training_config = dict(config)
        return self

    def save_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        try:
            from safetensors.torch import save_file
            save_file(
                self.model.state_dict(),
                path / "model.safetensors",
            )
        except ImportError:
            torch.save(
                self.model.state_dict(),
                path / "pytorch_model.bin",
            )
        self.tokenizer.save_pretrained(path)
        config = {
            "model": self.model_config,
            "training": self.training_config,
        }
        with open(path / "config.json", "w") as config_file:
            json.dump(config, config_file, indent=2)

    def to(self, device: str | torch.device):
        self.device = torch.device(device)
        self.model.to(self.device)
        return self
