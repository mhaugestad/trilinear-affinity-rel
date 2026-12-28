# Consolidated Research Findings

## Empirically supported findings

### 1. The affinity representation can memorise and direct familiar relationships

EXP-001 proved that the original base-plus-adapter model could learn the complete synthetic rule-based training population exactly. EXP-002 showed exact test recovery under unseen entities in a familiar generator. These findings establish training capacity and a useful entity-level control, not broad open-schema generalisation.

Evidence: [EXP-001](../../../RelationExtraction/experiments/exp001_rule_based_overfit/REPORT.md), [EXP-002](../../../RelationExtraction/experiments/exp002_entity_generalisation/REPORT.md).

### 2. Entity, linguistic, structural and relation generalisation are separate

EXP-003 showed degradation under wording and structural holdouts after strong entity-disjoint performance. EXP-006 showed a sharp gap between familiar and held-out relation types. Later DATA-06 experiments separated paraphrased descriptions, competing relations and unseen constructions.

Evidence: [EXP-003](../../../RelationExtraction/experiments/exp003_linguistic_generalisation/REPORT.md), [EXP-006](../../../RelationExtraction/experiments/exp006_zero_shot_relations/REPORT.md), [DATA-06](../../../RelationExtraction/data/datasets/controlled_semantic_generalisation/REPORT.md).

### 3. Affinity ranking is not equal to usable relation extraction

Held-out AP+ was nonzero in several open-schema experiments while exact positive recovery remained zero or small. EXP-006 and EXP-013c also showed that gold logits could remain negative or fail to cross threshold 0.5.

The supervised local programme similarly distinguishes strict relation F1 from relaxed F1 and token-pair F1.

Evidence: [EXP-006](../../../RelationExtraction/experiments/exp006_zero_shot_relations/REPORT.md), [EXP-013c](../../../RelationExtraction/experiments/exp013c_combined_diversity/REPORT.md), [local EXP-002](../../tasks/exp002_report.md).

### 4. Relation identification is the dominant supervised failure

At the 0.50 threshold, local EXP-002 found 213 spurious relations, 108 missing relations, 55 boundary errors and 7 classification errors among unmatched strict categories.

This supports prioritising relation presence and false-positive reduction over label classification or span decoding in the current supervised baseline.

Evidence: [EXP-002 report](../../tasks/exp002_report.md).

### 5. Small threshold changes improve extraction only marginally

EXP-003 found the strict relation optimum at threshold 0.55: 44.10% F1, compared with 43.74% at 0.50. The improvement was a 0.36 percentage-point absolute strict-F1 increase.

Evidence: [EXP-003 report](../../tasks/exp003_report.md).

### 6. Positive weighting can improve discrimination, but excessive weighting harms strict extraction

At weight 5.0, EXP-004 improved pair AP and strict relation F1. At weight 20.0, pair metrics improved further but strict relation F1 declined. Weight 5.0 and learning rate `5e-5` were retained as the final supervised combination.

Evidence: [EXP-004 report](../../tasks/exp004_report.md), [EXP-005 report](../../tasks/exp005_report.md).

### 7. Synthetic general relationship pretraining transfers better than rule-based pretraining in this repository

At threshold 0.50, synthetic pretraining produced 52.71% strict and 71.83% relaxed relation F1, compared with 48.01% and 69.58% for rule-based pretraining and 48.10% and 67.59% for EXP-005a.

Both pretrained models accelerated early fine-tuning. This is supported on a single seed and one CoNLL-04 validation protocol.

Evidence: [EXP-006 report](../../tasks/exp006_report.md).

### 8. Data diversity can improve separate semantic or structural properties

EXP-013a improved L2 description-semantic preference and exact positive recovery. EXP-013b improved L4 structural AP+ and exact positive recovery. These are supported observations within controlled, templated DATA-06/07 datasets.

Evidence: [EXP-013a](../../../RelationExtraction/experiments/exp013a_description_diversity/REPORT.md), [EXP-013b](../../../RelationExtraction/experiments/exp013b_structural_diversity/REPORT.md).

## Limited or inconclusive observations

- Joint trilinear encoding can improve unseen ranking, but EXP-010b did not demonstrate bidirectional semantic selection in its frozen unseen pairs.
- Independent trilinear encoding improved familiar extraction and some unseen pair selection, but its unseen ranking was weaker.
- Adapter-only training was competitive on one unseen metric but weaker on familiar exact extraction.
- Decoupled training improved selected base recall without improving overall relation extraction.
- Contrastive span-pair supervision did not improve extraction under the exact tested objective and coverage.
- Combined DATA-07 diversity improved L4 ranking but did not improve exact recovery and damaged L2/L3 in the single run.
- Curriculum versus mixed training is sensitive to macro versus pooled aggregation and source imbalance.

## Hypotheses that remain untested

- Multi-seed stability of EXP-010b, EXP-010c and EXP-013 diversity effects.
- Whether calibrated logit thresholds or presence classification improve exact extraction without ranking changes.
- Whether isolated text/relation encoding generalises beyond the EXP-010d diagnostic.
- Whether decoupled training works with alternative Stage 1 objectives or Stage 2 budgets.
- Whether contrastive supervision helps with higher coverage or a different objective.
- Whether description and structure diversity complement under a negative-cell-matched factorial design.
- Whether synthetic pretraining transfers to held-out external benchmarks or test data.

## Known methodological and architectural limitations

### Metrics

Pooled AP, positive-query AP+, equal-source macro AP, exact matrix recovery and relation-triple F1 answer different questions. They cannot be merged into a single claim.

### Decoder

The original project used rectangular connected-component decoding for affinity matrices. The local programme does not yet provide a fully benchmarked one-to-one relation-triple decoder with canonical entity boundaries.

### Data

The original programme used synthetic, AI-generated and converted datasets with incomplete human validation. FewRel PIDs were lost in converted artifacts, preventing direct unseen-PID conclusions. CoNLL-04, FewRel and synthetic-source text overlaps and conflicting negative annotations were not fully controlled.

### Seeds and significance

Most headline open-schema and supervised results use one seed. No significance or confidence interval is established.

### Thresholds

Several reports compare fixed 0.5 extraction with ranking-only metrics. Threshold sensitivity is not equivalent to discrimination or calibration.

### External benchmarks

No complete external-benchmark test establishes domain transfer. Local EXP-006 only evaluates CoNLL-04 validation for selection and deliberately does not use test data.

## Documentation and evidence gaps

1. EXP-007a superseded an incomplete EXP-007 protocol; original and corrected constructions must remain distinct.
2. FewRel original PIDs are unavailable in converted artifacts.
3. FewRel, ReDocRED and other external annotations lack complete human-adjudicated negative coverage.
4. Development-selected, matched-step and final checkpoints are documented inconsistently across original experiments.
5. The original relation-triple decoder is not a benchmarked public artifact.
6. Pretraining and fine-tuning checkpoints need consistent test split exclusion and repeat seeds.
7. The local EXP-004a run initially invoked test evaluation through the shared trainer; report conclusions ignore test metrics.

These gaps require independent data review or new experiments and are not resolved here.
