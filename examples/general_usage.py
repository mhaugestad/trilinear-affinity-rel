from src.relation_extractor import RelationExtractor


model = RelationExtractor.from_pretrained(
    "./exported_model",
    device="cpu",
)

relations = model.predict(
    text="John works for Microsoft.",
    relations=[
        "Organization the subject works for",
    ],
    threshold=0.5,
)
print(relations)
