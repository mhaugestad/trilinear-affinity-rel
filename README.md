# Trilinear Affinity for Relation Extraction

A lightweight, relation-conditioned encoder architecture for joint entity span and relation extraction.

Trilinear Affinity represents relationships as directed token-pair affinity matrices, conditioned on natural-language relation descriptions. Rather than first identifying entities and then classifying relationships between them, the model learns to identify both endpoints of a relationship directly.

The repository provides a general relationship pretrained model, an inference and decoding interface, and a training pipeline for fine-tuning on custom annotated data.

> **Scope:** The architecture was originally developed for open-schema, zero-shot relation extraction. While controlled experiments showed promising results, generalisation was not sufficiently robust. The current model is intended primarily as a pretrained foundation for supervised relation extraction.

## Architecture

### 1. Joint encoding

Relation descriptions and input text are passed through a single pretrained transformer encoder (DistilBERT in the reference implementation). Each relation description is followed by a trainable `[REL]` token whose contextualised representation acts as the relation embedding.

```text
[CLS] relation description 1 [REL] relation description 2 [REL] [SEP] input text [SEP]
```

```mermaid
flowchart TD
    A[Relation descriptions] --> C[Joint token sequence]
    B[Input text] --> C
    C --> D[DistilBERT encoder]
    D --> E[Text token representations]
    D --> F[REL token representations]
    E --> G[Subject projection]
    E --> H[Object projection]
    F --> I[Relation projection]
    G --> J[Trilinear affinity]
    H --> J
    I --> J
    J --> K[Relation-specific affinity matrices]
    K --> L[Threshold and connected-component decoding]
    L --> M[Structured relationships]
```

### 2. Trilinear affinity

Let $H \in \mathbb{R}^{N \times d}$ be the contextualised text representations and $R \in \mathbb{R}^{M \times d}$ the relation representations, where $N$ is the number of text tokens and $M$ the number of relation queries.

Three independent learned linear projections produce subject, object and relation vectors:

$$
S = HW_s, \qquad O = HW_o, \qquad Q = RW_r
$$

The affinity between subject token $i$ and object token $j$, conditioned on relation $m$, is:

$$
A_{mij} = \sum_{k=1}^{p} S_{ik} Q_{mk} O_{jk}
$$

Equivalently, for each relation:

$$
A_m = S\,\mathrm{diag}(Q_m)\,O^\top
$$

Here $p$ is the projection dimension (128 in the reference model). Each relation vector modulates the interaction between subject and object representations. Separate subject and object projections allow the model to represent directed relationships.

The resulting tensor has shape `[M, N, N]` for one example, or `[B, M, N, N]` for a padded batch. All relation queries are evaluated in one encoder pass. The affinity head scales quadratically with text length and linearly with the number of queries.

```mermaid
flowchart LR
    S[Subject vectors: N × p] --> X[Elementwise conditioning]
    R[Relation vector: p] --> X
    X --> Y[Matrix multiplication]
    O[Transposed object vectors: p × N] --> Y
    Y --> A[Affinity matrix: N × N]
    A --> B[Sigmoid probabilities]
```

### 3. Representing relationships as rectangles

Each annotated relationship is represented by the Cartesian product of its subject and object token spans. For example:

```text
John Smith works for Acme Corp.
```

For the query `Organization the subject works for`, the idealised binary target matrix is shown below (using words rather than actual subword tokens for clarity).

```text
                         Object tokens →
                 John Smith works  for  Acme  Corp
           John    ·     ·     ·     ·     ■     ■
          Smith    ·     ·     ·     ·     ■     ■
Subject   works    ·     ·     ·     ·     ·     ·
tokens ↓    for    ·     ·     ·     ·     ·     ·
           Acme    ·     ·     ·     ·     ·     ·
           Corp    ·     ·     ·     ·     ·     ·
```

The positive rectangle represents the relationship between `John Smith` and `Acme Corp`. The model produces a separate matrix for each requested relation description.

### 4. Training and decoding

The model is trained using masked binary cross-entropy with logits. Positive weighting compensates for the imbalance between positive and negative affinity cells. Padding is excluded from the loss and metrics. Relation queries with no annotated pairs have all-zero targets.

During inference:

1. Apply sigmoid to the affinity logits.
2. Threshold each relation-specific matrix.
3. Identify four-connected components.
4. Recover subject and object spans from component bounding boxes.
5. Map token spans back to character offsets in the original text.

This simple decoder has a known limitation: adjacent or overlapping rectangles can merge, and fragmented predictions can produce spurious relationships. Cell-level accuracy is therefore not equivalent to exact relation extraction accuracy.

## Getting started

Clone the repository and install its dependencies using the installation instructions supplied with the project. The examples below illustrate the intended public API; verify the import path and configuration format against the released implementation.

### Load a pretrained model

```python
from trilinear_affinity import RelationExtractor

model = RelationExtractor.from_pretrained(
    "YOUR_HF_NAMESPACE/trilinear-affinity-base"
)
```

A locally exported model directory can also be used in place of the Hub identifier.

### Extract relationships

```python
relations = model.predict(
    text="John Smith works for Acme Corp and lives in London.",
    relations=[
        "Organization the subject works for",
        "Location where the subject lives",
    ],
    threshold=0.5,
)

print(relations)
```

Predictions contain the relation description and subject/object spans, including character offsets. The example illustrates the requested relationships, not a guarantee of the pretrained model's predictions. Fine-tuning is recommended for reliable task-specific extraction.

### Prepare your own training data

Each example contains text and a list of relation queries. A query may have multiple annotated pairs or no pairs at all.

```python
example = {
    "id": "example-001",
    "text": "John Smith works for Acme Corp.",
    "relations": [
        {
            "description": "Organization the subject works for",
            "pairs": [
                {
                    "subject": {"start": 0, "end": 10},
                    "object": {"start": 21, "end": 30},
                }
            ],
        },
        {
            "description": "Location where the subject lives",
            "pairs": [],
        },
    ],
}
```

Offsets are zero-based character indices with exclusive end positions. Relation direction matters: descriptions must agree with the annotated subject and object. Use empty `pairs` only when the queried relation is absent from the text, not merely unannotated.

### Fine-tune and save

```python
# Supply annotated training and validation datasets in the format above,
# and a training configuration supported by the repository.
model.fit(
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    config=training_config,
)

model.save_pretrained("./my-relation-model")
```

```python
model = RelationExtractor.from_pretrained("./my-relation-model")
```

The reference training pipeline uses PyTorch Lightning. A starting configuration from the supervised experiments is:

| Parameter | Value |
|---|---:|
| Encoder | DistilBERT base uncased |
| Projection dimension | 128 |
| Learning rate | 5e-5 |
| Positive weight | 5.0 |
| Weight decay | 0.01 |
| Batch size | 16 |
| Fine-tuning epochs | 30 |
| Decoding threshold | 0.50 |

These are experimental reference settings, not universally optimal defaults. Select thresholds and checkpoints using validation data.

## Pretrained model and datasets

The general relationship pretrained model uses the synthetic dataset below, before task-specific CoNLL-04 fine-tuning.

| Artefact | Train | Validation / dev | Test |
|---|---:|---:|---:|
| Rule-based relationship dataset | 4,284 | 918 | 918 |
| Synthetic relationship dataset with negatives | 41,652 | 5,210 | 5,218 |

Hugging Face repositories (replace placeholders after publication):

- [Pretrained model](https://huggingface.co/mhaugestad/trilinear-affinity-base)
- [Synthetic dataset](https://huggingface.co/datasets/mhaugestad/relation-extraction-synthetic)

## Experimental results

The supervised experiments use CoNLL-04 with 922 training, 231 validation and 288 test examples. The following results are from the validation split, at threshold 0.50.

| Configuration | Pair AP | Pair F1 | Strict relation F1 | Relaxed relation F1 |
|---|---:|---:|---:|---:|
| Initial supervised baseline | 61.30% | 61.18% | 43.74% | 64.98% |
| Optimised supervised baseline | 63.59% | 64.14% | 48.10% | 67.59% |
| Synthetic pretraining + fine-tuning | 68.56% | 66.93% | **52.71%** | **71.83%** |

Strict matching requires the correct relation and exact subject/object boundaries. Relaxed matching requires the correct relation and overlapping subject/object spans. Both use one-to-one matching.

Synthetic pretraining improved strict validation F1 by 4.61 percentage points over the optimised supervised baseline. It also reached approximately the baseline's peak pair F1 by fine-tuning epoch 5 rather than epoch 23.

These results are single-seed observations, not state-of-the-art claims. The pretraining datasets differ substantially in size and training budget, so the comparison does not isolate data quality. Faster fine-tuning does not establish lower total compute or improved sample efficiency. The table does not report final held-out test performance.

## Research journey

The project began with the hypothesis that natural-language relation descriptions could enable open-schema extraction with a lightweight encoder. Early versions used a base bilinear affinity matrix and relation-conditioned low-rank adapters. Although controlled experiments were successful, generalisation to unfamiliar linguistic patterns and relation descriptions remained difficult.

The architecture was subsequently simplified to direct trilinear affinity and investigated as a supervised relation extraction model. Experiments on threshold calibration, positive loss weighting, projection capacity and learning rate revealed a persistent gap between token-pair discrimination and exact relation recovery. General relationship pretraining then demonstrated useful downstream transfer, particularly with synthetic data.

Further research documentation:

- [Research history](docs/research/research_history.md)
- [Experiment register](docs/research/experiment_register.md)
- [Research findings](docs/research/research_findings.md)

## Limitations

- Arbitrary relation descriptions are supported by the interface, but reliable zero-shot generalisation has not been established.
- Connected-component decoding can merge adjacent or overlapping relationships and fragment incomplete predictions.
- The cell-level training objective does not directly optimise exact span-level extraction.
- Joint encoding is limited by the encoder context window; the affinity tensor grows quadratically with text length.
- Synthetic and rule-based training data may introduce linguistic and annotation biases.
- Evaluation is limited to the reported datasets and experimental protocols.

## License

See the repository license and the individual model and dataset cards for applicable terms and upstream attribution. Confirm these terms before public release.
