# Consolidated Research Findings

## Empirically supported findings

### 1. The affinity representation can memorise familiar relationships

Early work proved that the original base-plus-adapter model could learn the complete
synthetic rule-based training population exactly and recover exact test relations
under unseen entities in a familiar generator. These findings establish training
capacity and a useful entity-level control, not broad open-schema generalisation.

### 2. Entity, linguistic, structural and relation generalisation are separate

Wording and structural holdouts degraded performance after strong entity-disjoint
performance. Held-out relation types showed a sharp gap from familiar or
paraphrased familiar relations. Later controlled studies separated paraphrased
descriptions, competing relations and unseen constructions.

### 3. Affinity ranking is not equal to usable relation extraction

Held-out positive-query average precision remained nonzero in several open-schema
studies while exact positive recovery remained zero or small. Gold logits could
remain negative or fail to cross the extraction threshold.

The supervised programme similarly distinguishes strict relation F1 from relaxed
F1 and token-pair F1.

### 4. Relation identification is the dominant supervised failure

At the 0.50 threshold, error analysis found 213 spurious relations, 108 missing
relations, 55 boundary errors and 7 classification errors among unmatched strict
categories.

This supports prioritising relation presence and false-positive reduction over label
classification or span decoding in the current supervised baseline.

Evidence: [error-analysis report](../../tasks/exp002_report.md).

### 5. Small threshold changes improve extraction only marginally

The strict relation optimum was at threshold 0.55: 44.10% F1, compared with 43.74%
at 0.50. The improvement was a 0.36 percentage-point absolute strict-F1 increase.

Evidence: [threshold report](../../tasks/exp003_report.md).

### 6. Positive weighting can improve discrimination, but excessive weighting harms strict extraction

A positive affinity weight of 5.0 improved pair AP and strict relation F1. A weight
of 20.0 improved pair metrics further but strict relation F1 declined. Weight 5.0
and learning rate `5e-5` were retained as the final supervised combination.

Evidence: [weighting report](../../tasks/exp004_report.md),
[capacity and learning-rate report](../../tasks/exp005_report.md).

### 7. Synthetic general relationship pretraining transfers better than rule-based pretraining in this repository

At threshold 0.50, synthetic pretraining produced 52.71% strict and 71.83% relaxed
relation F1, compared with 48.01% and 69.58% for rule-based pretraining and 48.10%
and 67.59% for the earlier supervised baseline.

Both pretrained models accelerated early fine-tuning. This is supported on a single
seed and one CoNLL-04 validation protocol.

Evidence: [pretraining report](../../tasks/exp006_report.md).

### 8. Data diversity can improve separate semantic or structural properties

Description diversity improved semantic preference and exact positive recovery.
Structural diversity improved structural ranking and exact positive recovery. These
are supported observations within controlled, templated datasets.

## Limited or inconclusive observations

- Joint trilinear encoding can improve unseen ranking, but the frozen joint model did not demonstrate bidirectional semantic selection in its competing unseen pairs.
- Independent trilinear encoding improved familiar extraction and some unseen pair selection, but its unseen ranking was weaker.
- Adapter-only training was competitive on one unseen metric but weaker on familiar exact extraction.
- Decoupled training improved selected base recall without improving overall relation extraction.
- Contrastive span-pair supervision did not improve extraction under the exact tested objective and coverage.
- Combined description and structure diversity improved structural ranking but did not improve exact recovery and damaged lower generalisation levels in the single run.
- Curriculum versus mixed training is sensitive to macro versus pooled aggregation and source imbalance.

## Hypotheses that remain untested

- Multi-seed stability of joint/independent encoding and controlled-diversity effects.
- Whether calibrated logit thresholds or presence classification improve exact extraction without ranking changes.
- Whether isolated text/relation encoding generalises beyond the diagnostic setup.
- Whether decoupled training works with alternative first-stage objectives or second-stage budgets.
- Whether contrastive supervision helps with higher coverage or a different objective.
- Whether description and structure diversity complement under a negative-cell-matched factorial design.
- Whether synthetic pretraining transfers to held-out external benchmarks or test data.

## Known methodological and architectural limitations

### Metrics

Pooled AP, positive-query AP+, equal-source macro AP, exact matrix recovery and relation-triple F1 answer different questions. They cannot be merged into a single claim.

### Decoder

The original project used rectangular connected-component decoding for affinity matrices. The supervised programme does not yet provide a fully benchmarked one-to-one relation-triple decoder with canonical entity boundaries.

### Data

The original programme used synthetic, AI-generated and converted datasets with incomplete human validation. Source relation identifiers were lost in converted artifacts, preventing direct conclusions about those source relations. Text overlap and conflicting negative annotations across external sources were not fully controlled.

### Seeds and significance

Most headline open-schema and supervised results use one seed. No significance or confidence interval is established.

### Thresholds

Several reports compare fixed 0.5 extraction with ranking-only metrics. Threshold sensitivity is not equivalent to discrimination or calibration.

### External benchmarks

No complete external-benchmark test establishes domain transfer. Synthetic-pretraining evaluation deliberately uses CoNLL-04 validation for selection and does not use test data.

## Documentation and evidence gaps

1. The exploratory volume/diversity protocol was superseded by a corrected protocol; original and corrected constructions must remain distinct.
2. Source relation identifiers are unavailable in converted artifacts.
3. External annotations lack complete human-adjudicated negative coverage.
4. Development-selected, matched-step and final checkpoints are documented inconsistently across the original studies.
5. The original relation-triple decoder is not a benchmarked public artifact.
6. Pretraining and fine-tuning checkpoints need consistent test split exclusion and repeat seeds.
7. One supervised weighting run initially invoked test evaluation through the shared trainer; report conclusions ignore test metrics.

These gaps require independent data review or new experiments and are not resolved here.
