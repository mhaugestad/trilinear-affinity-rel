# Consolidated Research Register

This register combines the open-schema research and the supervised trilinear-affinity
programme. It preserves partial and negative studies. Values apply only under the
metric and dataset conventions described in the repository reports.

| Study | Question or hypothesis | Architecture and dataset | Key result | Conclusion |
|---|---|---|---|---|
| Base-plus-adapter memorisation study | Can the original architecture learn affinity rectangles? | Base affinity plus rank-16 adapter; 380 rule-based examples | 1,300 exact relation matrices; perfect pooled ranking/F1 in overlapping train and validation | Establishes memorisation capacity, not broad open-schema generalisation |
| Unseen-entity generalisation study | Do familiar structures generalise to unseen entities? | Same base/adapter; entity-disjoint rule-based split | 194/194 positive and 146/146 negative test relations exact | Strong in-distribution entity generalisation |
| Wording and structure holdout study | Does entity generalisation extend to wording and structure? | Base/adapter; lexical and structural holdouts | Control AP 1.0; lexical 0.250; structural 0.497 | Entity generalisation is not linguistic generalisation |
| Expanded-source study | Does expanded source data improve transfer? | Rule-only, synthetic-only and combined; base/adapter | Combined pooled AP 0.9863; source-specific trade-offs | Inconclusive across source metrics and contamination |
| Curriculum study | How does cumulative curriculum learning compare with mixed training? | Four sources; base/adapter | Equal-source macro AP 0.6861 curriculum versus 0.6577 mixed; pooled ranking reversed | Curriculum advantage is metric- and source-dependent |
| FewRel description study | Do familiar relation descriptions generalise to FewRel relations? | Familiar-description audit | Familiar FewRel AP 0.9183; unseen semantic groups not established | Partial result; converted artifacts omitted source relation identifiers |
| Held-out relation study | Can held-out relation types be extracted? | Held-out six-family relation study | Familiar AP+ 0.9723; held-out AP+ 0.0384; zero held-out exact positives | Open-schema exact extraction ruled out for the tested fixed configuration |
| Base/adapter decomposition study | Do base localisation and relation selection separate? | Base/adapter decomposition | Base union recall 0.5589/0.5867; held-out gold logits suppressed | Base retained localisation better than the adapter retained semantics |
| Data-volume and diversity study | What do volume and semantic diversity contribute? | Five exploratory data conditions | Completed runs, unresolved construction and metric integrity | Exploratory; superseded where corrected by the matched-negative follow-up |
| Corrected volume/diversity study | Repeat the volume and diversity study with corrected negative matches | Five corrected conditions | Five runs completed with frozen holdouts | Results remain nonmonotonic and confounded |
| Base/adapter mechanism study | What happens mechanistically in the base and adapter? | Matched and selected checkpoints | Base family AP+ and gold activation deteriorated after a selected training step | Sparse held-out gold activation; no clean causal decomposition |
| Decoupled-training study | Can localisation then conditioning improve extraction? | Base union stage then frozen-base adapter stage | Unseen AP+ 0.1896 to 0.1424; exact positive 3.43% to 0%; familiar also fell | This procedure did not improve extraction |
| Adapter-only study | Is an adapter-only update sufficient? | Rank-16 adapter without base affinity | Unseen AP+ 0.1901; familiar AP+ 0.8401 versus 0.8922 joint | No deployment-ready substitute demonstrated |
| Early-conditioning study | How does conditioning change across checkpoints? | Early and selected-description diagnostics | Early unseen ranking was description-insensitive; selected familiar discrimination improved | Learning-duration and conditioning effects remain |
| Joint/independent encoding study | How do joint and independent encoding interact with adapter and trilinear heads? | Two-by-two factorial controlled suite | Joint trilinear unseen AP+ 0.3102, 0/112 competing selections; independent trilinear familiar AP+ 0.8765, 12/112 selections | Ranking and semantic selection diverge |
| Conditioning-interference diagnostic | Is joint conditioning causing query interference? | Independent diagnostic from a frozen joint model | Isolating text and relation pathways improved pair selection | Query interference is supported but not fully causal |
| Contrastive-supervision study | Can contrastive span-pair supervision help? | Joint trilinear model with contrastive loss | Familiar/unseen AP+ fell 0.7950/0.3102 to 0.6919/0.1639 | The exact objective was not a demonstrated benefit |
| Contrastive-failure diagnostic | Why did contrastive supervision fail? | Sparse-anchor and gradient/collapse diagnostics | Sparse anchors, projection cosine collapse, no demonstrated large gradient conflict | No confidence for or against general contrastive training |
| Controlled-semantic baseline | Establish a baseline for controlled semantic generalisation | Joint trilinear; 1,000/200/200 examples across five generalisation levels | Level 2 AP+/preference 0.810/0.320; level 4 0.316/0.800 | Baseline for controlled diversity studies |
| Description-diversity study | Improve unseen semantics through relation-description diversity | Controlled description-diversity data plus a joint-trilinear starting state | Level 2 preference/AP+/exact+ 0.515/0.888/0.300 | Improved semantic preference, limited localisation gain |
| Structural-diversity study | Improve unseen structures through passage and structural diversity | Controlled structural-diversity data plus a joint-trilinear starting state | Level 4 AP+/exact+ 0.589/0.470 | Improved structural ranking/recovery; possessives remained poor |
| Combined-diversity study | Combine description and structural diversity | Combined controlled diversity plus a joint-trilinear starting state | Level 4 AP+ 0.778, exact+ 0.000; Level 2 preference 0.305 | Not a reliable complementary or default dataset |
| Direct-trilinear baseline | Test token-pair and relation decoding | Direct trilinear affinity; CoNLL-04 | 57.13% token-pair F1; 38.74% strict relation F1; ground-truth 100% | Supervised baseline established |
| Relation-error analysis | Partition relation extraction errors | Existing checkpoint; CoNLL-04 validation | 213 spurious, 55 boundary, 108 missing, 7 classification | Relation identification is the primary bottleneck |
| Threshold-calibration study | Calibrate the affinity threshold | Existing checkpoint; validation threshold sweep | 0.55 strict F1 44.10% versus 43.74% at 0.50 | Threshold gain is small |
| Positive-loss weighting study | Compare positive affinity loss weighting | Positive weights 5.0 and 20.0; CoNLL-04 | Weight 5: pair AP 62.20%, strict F1 46.02%; weight 20: pair AP 64.80%, strict F1 42.30% | Weight 5 preferred |
| Learning-rate and capacity study | Compare learning rate and projection capacity | Learning rate 5e-5 or dimension 256; weight 5.0 | Learning rate 5e-5 strict F1 48.10%; dimension 256 strict F1 44.89% at 0.50 | Learning-rate configuration became the final supervised baseline |
| Data-pipeline generalisation | Generalise the CoNLL-04 and pretraining pipeline | Variable relation descriptions and pairs | 19 tests passed; all pretraining ground-truth targets recovered | Pipeline ready for pretraining |
| Rule-based pretraining | Pretrain on rule-based general relationships, then fine-tune | Five pretraining epochs plus 30 CoNLL-04 epochs | Pair F1 65.22%, strict F1 48.01%, relaxed F1 69.58% | Accelerated learning; final strict gain unclear |
| Synthetic pretraining | Pretrain on synthetic general relationships, then fine-tune | Five pretraining epochs plus 30 CoNLL-04 epochs | Pair F1 66.93%, strict F1 52.71%, relaxed F1 71.83% | Synthetic pretraining produced the strongest final result |

## Protocols that prevent direct comparison

- Pooled AP, equal-source macro AP, positive-query AP+ and full relation-triple F1 are different metrics.
- Development-selected, matched-step and final checkpoints are not interchangeable.
- Some expanded-source studies used exact text overlap and source-annotation inconsistencies.
- The converted FewRel artifacts omit source relation identifiers and cannot establish semantic holdouts.
- Supervised records evaluate validation only and do not report test-set metrics.
- No historical report provides a fully benchmarked, one-to-one relation-triple decoder across all datasets.
