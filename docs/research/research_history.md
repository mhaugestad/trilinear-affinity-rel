# Consolidated Research History

## Scope

This record covers the original open-schema relation extraction programme in the sibling `RelationExtraction` repository and the subsequent supervised trilinear-affinity programme in this repository. It records completed, partial and negative experiments. It does not treat AP alone as relation extraction success or reconstruct missing evidence.

## 1. Original motivation

The research asked whether an encoder could extract directed subject-object relationships when the relationship was described in natural language, rather than selected from a fixed class logit. The intended representation was a token-pair affinity matrix for each relation query. It was designed to support familiar and unseen entities, directional arguments and explicit negative relation queries.

The original architecture is documented in [the project README](../../../RelationExtraction/README.md). It used a relation-independent base affinity, a relation-conditioned low-rank update, and rectangular component decoding.

## 2. Base affinity and low-rank adapter

The base-plus-adapter formulation projected text into subject-like and object-like spaces, formed a general affinity matrix, and added a relation-conditioned rank-16 update. The conditioner generated a `16 x 16` matrix from a pooled relation description.

- Motivation: share generic localisation across relations while adapting candidate selection by relation.
- Approach: joint text/relation handling, shared encoder and base projections, rank-16 relation-conditioned update.
- Evidence: EXP-001 memorised the complete synthetic rule-based population; EXP-002 recovered every positive and negative test matrix under unseen entities.
- Learning: entity-disjoint generalisation did not imply linguistic or relation generalisation.

Source: [original architecture register](../../../RelationExtraction/docs/research/ARCHITECTURE_REGISTER.md), [EXP-001](../../../RelationExtraction/experiments/exp001_rule_based_overfit/REPORT.md), [EXP-002](../../../RelationExtraction/experiments/exp002_entity_generalisation/REPORT.md).

## 3. Controlled generalisation difficulties

EXP-003 withheld wording variants and sentence templates. Familiar control AP was 1.0, while the lexical holdout fell to 0.250 AP and the structural holdout to 0.497 AP.

EXP-004 and EXP-005 expanded the data and compared rule-based, synthetic, CoNLL04 and FewRel sources. Combined training and curriculum learning showed some transfer, but source overlap, annotation gaps and pooled versus macro aggregation prevented clean causal comparisons.

The open-schema held-out relation study was decisive. EXP-006 found familiar or paraphrased familiar AP+ around 0.97 but held-out AP+ around 0.038. No held-out positive relation was recovered exactly at threshold 0.5. EXP-006a showed that the base retained more localisation than the adapter retained semantic specificity.

Sources: [EXP-003](../../../RelationExtraction/experiments/exp003_linguistic_generalisation/REPORT.md), [EXP-004](../../../RelationExtraction/experiments/exp004_expanded_training_data/REPORT.md), [EXP-005](../../../RelationExtraction/experiments/exp005_curriculum_learning/REPORT.md), [EXP-006](../../../RelationExtraction/experiments/exp006_zero_shot_relations/REPORT.md), [EXP-006a](../../../RelationExtraction/experiments/exp006a_affinity_decomposition/REPORT.md).

## 4. Architecture and objective variants

EXP-008 decoupled base localisation from adapter training but did not improve overall extraction. EXP-009 removed the base affinity and found similar unseen ranking but weaker familiar extraction. EXP-011 added span-pair contrastive supervision and lost familiar and unseen extraction at matched and selected checkpoints.

EXP-010 introduced the direct trilinear head and compared joint and independent relation encoding:

- EXP-010b, joint encoding plus trilinear affinity, achieved unseen AP+ 0.3102 but selected neither member of 0 of 112 frozen unseen competing pairs.
- EXP-010c, independent encoding plus trilinear affinity, reached familiar AP+ 0.8765 and selected 12 of 112 unseen competing pairs, but weaker unseen ranking.
- EXP-010d found that separating text and relation pathways improved semantic pair selection in a diagnostic subset.

The original open-schema programme consequently parked reliability claims around unseen exact extraction. Ranking, thresholded extraction and semantic selection remained distinct outcomes.

Sources: [EXP-008](../../../RelationExtraction/experiments/exp008_decoupled_training/REPORT.md), [EXP-009](../../../RelationExtraction/experiments/exp009_adapter_only/REPORT.md), [EXP-010](../../../RelationExtraction/experiments/exp010_joint_encoding/REPORT.md), [EXP-010d](../../../RelationExtraction/experiments/exp010d_conditioning_diagnostics/REPORT.md), [EXP-011](../../../RelationExtraction/experiments/exp011_span_pair_contrastive/REPORT.md).

## 5. Controlled description and structure studies

DATA-06 established a controlled L0-L4 benchmark. DATA-07a increased relation-description diversity, DATA-07b increased passage and structural diversity, and DATA-07c combined the interventions.

- EXP-013a improved L2 strict semantic preference from 0.320 to 0.515 and exact positive recovery from 0.130 to 0.300.
- EXP-013b improved L4 AP+ from 0.316 to 0.589 and exact positive recovery from 0.015 to 0.470.
- EXP-013c improved L4 AP+ to 0.778 but produced zero exact positive recovery and reduced L2/L3 performance.

These studies established separate, limited benefits but did not establish reliable open-schema exact extraction or a default combined dataset.

Sources: [DATA-06](../../../RelationExtraction/data/datasets/controlled_semantic_generalisation/REPORT.md), [DATA-07a](../../../RelationExtraction/data/datasets/controlled_description_diversity/REPORT.md), [DATA-07b](../../../RelationExtraction/data/datasets/controlled_structural_diversity/REPORT.md), [DATA-07c](../../../RelationExtraction/data/datasets/controlled_combined_diversity/REPORT.md), [EXP-013c](../../../RelationExtraction/experiments/exp013c_combined_diversity/REPORT.md).

## 6. Transition to supervised trilinear affinity

The subsequent supervised programme simplified the architecture to direct trilinear affinity: three subject, object and relation projections, followed by a relation-modulated subject-object interaction. It retained the encoder, 128-dimensional projections, valid-cell BCE and rectangular component decoder.

EXP-001 in this repository established a 57.13% token-pair F1 and 38.74% strict relation F1 baseline, with ground-truth decoding recovering 100% of validation and test relations.

EXP-002 found 213 spurious relations versus 55 boundary, 108 missing and 7 classification errors among its unmatched strict categories. This made relation identification the primary error category, not label classification or span-only decoding.

EXP-003 showed that threshold 0.55 maximised strict relation F1 at 44.10%, versus 43.74% at threshold 0.50.

Sources: [local EXP-001 specification](../../tasks/exp004.md), [local EXP-002 report](../../tasks/exp002_report.md), [local EXP-003 report](../../tasks/exp003_report.md), [trilinear implementation](../../src/model.py), [decoder](../../src/decoder.py).

## 7. Positive weighting and limited optimisation

EXP-004 compared positive affinity weights 5.0 and 20.0 against the weight-1.0 baseline.

- Weight 5.0 improved validation pair AP from 61.30% to 62.20%, pair F1 from 61.18% to 62.87%, and strict relation F1 from 43.74% to 46.02% at threshold 0.50.
- Weight 20.0 improved pair AP to 64.80% and pair F1 to 64.65%, but strict relation F1 fell to 42.30% at threshold 0.50.

EXP-005 kept weight 5.0 and compared learning rate and projection dimension. Learning rate `5e-5` reached 48.10% strict relation F1 at threshold 0.50. Projection dimension 256 improved pair AP and relaxed F1 but reached only 44.89% strict F1 at threshold 0.50. The learning-rate configuration became EXP-005a.

Sources: [EXP-004 report](../../tasks/exp004_report.md), [EXP-005 report](../../tasks/exp005_report.md).

## 8. General relationship pretraining

PRE-001 generalised the data pipeline to per-example relation descriptions and variable relation counts. It verified every pretraining split with ground-truth target reconstruction and found no invalid spans or sequence lengths over 512.

EXP-006 pretrained five epochs on rule-based or synthetic general relationship data and fine-tuned each model for 30 epochs on CoNLL-04.

At threshold 0.50:

- EXP-005a baseline: pair F1 64.14%, strict relation F1 48.10%, relaxed relation F1 67.59%.
- Rule-based pretraining: pair F1 65.22%, strict relation F1 48.01%, relaxed relation F1 69.58%.
- Synthetic pretraining: pair F1 66.93%, strict relation F1 52.71%, relaxed relation F1 71.83%.

Both pretrained runs improved early learning. Synthetic pretraining provided the strongest final strict and relaxed relation result.

Sources: [PRE-001 report](../../tasks/pre001_report.md), [EXP-006 report](../../tasks/exp006_report.md).
