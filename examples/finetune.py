from src.relation_extractor import RelationExtractor


train_dataset = [{
    "id": "001",
    "text": "John works for Microsoft.",
    "relations": [{
        "description": "Organization the subject works for",
        "pairs": [{
            "subject": {"start": 0, "end": 4},
            "object": {"start": 15, "end": 24},
        }],
    }],
}]

model = RelationExtractor.from_pretrained("./exported_model")
model.fit(
    train_dataset=train_dataset,
    val_dataset=train_dataset,
    config={
        "seed": 42,
        "training": {
            "learning_rate": 5e-5,
            "weight_decay": 0.01,
            "pos_weight": 5.0,
            "threshold": 0.5,
        },
        "data": {
            "batch_size": 16,
            "num_workers": 0,
        },
        "trainer": {
            "accelerator": "auto",
            "devices": 1,
            "max_epochs": 30,
        },
        "checkpoint": {
            "dirpath": "./finetune_checkpoints",
            "monitor": "val_f1",
            "mode": "max",
            "save_top_k": 1,
            "save_last": True,
        },
    },
)
model.save_pretrained("./fine_tuned_model")
