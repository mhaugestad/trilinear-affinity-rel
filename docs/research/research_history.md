# Consolidated Research History

## Scope

This record covers the original open-schema relation extraction programme and the
subsequent supervised trilinear-affinity programme in this repository. It records
completed, partial and negative studies. It does not treat ranking metrics alone
as relation extraction success or reconstruct missing evidence.

## 1. Original motivation

The research asked whether an encoder could extract directed subject-object
relationships when the relationship was described in natural language, rather than
selected from a fixed class logit. The intended representation was a token-pair
affinity matrix for each relation query. It was designed to support familiar and
unseen entities, directional arguments and explicit negative relation queries.

The original architecture used a relation-independent base affinity, a
relation-conditioned low-rank update and rectangular component decoding.

## 2. Base affinity and low-rank adapter

The base-plus-adapter formulation projected text into subject-like and object-like
spaces, formed a general affinity matrix and added a relation-conditioned rank-16
update. The conditioner generated a `16 x 16` matrix from a pooled relation
description.

- Motivation: share generic localisation across relations while adapting candidate selection by relation.
- Approach: joint text/relation handling, shared encoder and base projections, rank-16 relation-conditioned update.
- Evidence: the memorisation study learned the complete synthetic rule-based population; the unseen-entity study recovered every positive and negative test matrix under unseen entities.
- Learning: entity-disjoint generalisation did not imply linguistic or relation generalisation.

## 3. Controlled generalisation difficulties

The wording and structure holdout study withheld wording variants and sentence
templates. Familiar control AP was 1.0, while the lexical holdout fell to 0.250 AP
and the structural holdout to 0.497 AP.

The expanded-source and curriculum studies compared rule-based, synthetic, CoNLL-04
and FewRel sources. Combined training and curriculum learning showed some transfer,
but source overlap, annotation gaps and pooled versus macro aggregation prevented
clean causal comparisons.

The open-schema held-out relation study was decisive. It found familiar or
paraphrased-familiar positive-query AP+ around 0.97 but held-out AP+ around 0.038.
No held-out positive relation was recovered exactly at threshold 0.5. A later
base/adapter decomposition showed that the base retained more localisation than
the adapter retained semantic specificity.

## 4. Architecture and objective variants

Decoupled training separated base localisation from adapter training but did not
improve overall extraction. Adapter-only training removed the base affinity and
found similar unseen ranking but weaker familiar extraction. Contrastive span-pair
supervision lost familiar and unseen extraction at matched and selected checkpoints.

The trilinear-encoding study introduced the direct trilinear head and compared joint
and independent relation encoding:

- Joint encoding plus trilinear affinity achieved unseen AP+ 0.3102 but selected neither member of 0 of 112 frozen unseen competing pairs.
- Independent encoding plus trilinear affinity reached familiar AP+ 0.8765 and selected 12 of 112 unseen competing pairs, but its unseen ranking was weaker.
- An independent conditioning diagnostic found that separating text and relation pathways improved semantic pair selection in a diagnostic subset.

The original open-schema programme consequently parked reliability claims around
unseen exact extraction. Ranking, thresholded extraction and semantic selection
remained distinct outcomes.

## 5. Controlled description and structure studies

A controlled benchmark established five generalisation levels. Separate studies
increased relation-description diversity and passage/structural diversity, while a
third combined both interventions.

- Description diversity improved level-2 strict semantic preference from 0.320 to 0.515 and exact positive recovery from 0.130 to 0.300.
- Structural diversity improved level-4 AP+ from 0.316 to 0.589 and exact positive recovery from 0.015 to 0.470.
- Combined diversity improved level-4 AP+ to 0.778 but produced zero exact positive recovery and reduced lower-level performance.

These studies established separate, limited benefits but did not establish reliable
open-schema exact extraction or a default combined dataset.

## 6. Transition to supervised trilinear affinity

The subsequent supervised programme simplified the architecture to direct trilinear
affinity: three subject, object and relation projections, followed by a
relation-modulated subject-object interaction. It retained the encoder,
128-dimensional projections, valid-cell binary cross-entropy and rectangular
component decoder.

The direct-trilinear baseline established 57.13% token-pair F1 and 38.74% strict
relation F1, with ground-truth decoding recovering 100% of validation and test
relations.

Relation error analysis found 213 spurious relations versus 55 boundary, 108 missing
and 7 classification errors among unmatched strict categories. This made relation
identification the primary error category, not label classification or span-only
decoding.

A threshold sweep showed that 0.55 maximised strict relation F1 at 44.10%, versus
43.74% at threshold 0.50.

Repository evidence:

- [supervised baseline specification](../../tasks/exp004.md)
- [relation-error report](../../tasks/exp002_report.md)
- [threshold report](../../tasks/exp003_report.md)
- [trilinear implementation](../../src/model.py)
- [decoder](../../src/decoder.py)

## 7. Positive weighting and limited optimisation

The positive-loss study compared positive affinity weights 5.0 and 20.0 against a
weight of 1.0.

- Weight 5.0 improved validation pair AP from 61.30% to 62.20%, pair F1 from 61.18% to 62.87%, and strict relation F1 from 43.74% to 46.02% at threshold 0.50.
- Weight 20.0 improved pair AP to 64.80% and pair F1 to 64.65%, but strict relation F1 fell to 42.30% at threshold 0.50.

The subsequent optimisation study kept weight 5.0 and compared learning rate and
projection dimension. Learning rate `5e-5` reached 48.10% strict relation F1 at
threshold 0.50. Projection dimension 256 improved pair AP and relaxed F1 but reached
only 44.89% strict F1. The learning-rate configuration became the final supervised
baseline.

Repository evidence:

- [weighting report](../../tasks/exp004_report.md)
- [optimisation report](../../tasks/exp005_report.md)

## 8. General relationship pretraining

The data-pipeline generalisation added per-example relation descriptions and
variable relation counts. It verified every pretraining split with ground-truth
target reconstruction and found no invalid spans or sequence lengths over 512.

Rule-based and synthetic general-relationship pretraining each ran for five epochs
before fine-tuning for 30 epochs on CoNLL-04.

At threshold 0.50:

- The supervised baseline: pair F1 64.14%, strict relation F1 48.10%, relaxed relation F1 67.59%.
- Rule-based pretraining: pair F1 65.22%, strict relation F1 48.01%, relaxed relation F1 69.58%.
- Synthetic pretraining: pair F1 66.93%, strict relation F1 52.71%, relaxed relation F1 71.83%.

Both pretrained runs improved early learning. Synthetic pretraining provided the
strongest final strict and relaxed relation result.

Repository evidence:

- [data-pipeline report](../../tasks/pre001_report.md)
- [pretraining report](../../tasks/exp006_report.md)
