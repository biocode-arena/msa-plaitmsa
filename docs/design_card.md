# Design card: plaitmsa (msa)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| muscle | 0.598 | 0.542 |
| famsa | 0.423 | 0.458 |
| mafft | 0.715 | 0.875 |
| clustalo | 0.494 | 0.583 |
| kalign | 0.500 | 0.500 |

mafft explains the largest share of this tool's components alone (0.875).

## Outside the library

RUS is 0.000: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 3 unmapped items as explained gives RUS 0.000; counting them as unexplained gives 0.219.

The reference tools score 0.083 to 0.357 against each other; this tool is below that range. Leave-one-out RUS of each reference, scored against the other references: muscle 0.083, famsa 0.321, mafft 0.333, clustalo 0.357, kalign 0.250. Each reference is scored against the other 4 references and this tool against all 5, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.000, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Every component is explained by at least one reference tool.

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| pairwise_distance | Guide-tree distance is the complement of dense posterior concentration, max(0, 1-sum(P^2)/sum(P)), with a fallback when posterior mass is negligible. | No family/method fits literally: this statistic uses all dense posterior entries without scoring or decoding a full pairwise alignment, so pairwise_alignment_score and its posterior_expected_accuracy variant do not describe it. It is also not identity from an existing multiple alignment. |
| residue_scoring | Retained posterior entries are raised to a power chosen from family size and mean raw-posterior support before consistency, leaving discarded entries absent. | No family/method fits this adaptive score calibration: it is neither posterior inference nor third-sequence consistency nor a trained score model. The transformation rule is a methodological choice, not merely a default exponent value. |
| gap_model | Profile gap costs are globally scaled by a capped ratio of summed row-maximum posterior-derived support to summed pairwise minimum sequence lengths. | The gap_costs family applies, but no method fits this global support-based calibration: family_size_gap_scaling specifies a factor based on the number of input sequences, whereas this factor is calculated from posterior support and lengths; position_specific_gap_penalty instead describes column-dependent costs. |

Slots in which the mapping found no component: pairwise_distance, iterative_refinement, auxiliary_evidence.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 170 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 0f6b59f18406.
- Reference library: msa_sota_v1 (muscle, famsa, mafft, clustalo, kalign).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
