# Results: synthetic data (seed 7)

Gold set: 300 notes, 218 positive labels.
Inter-annotator agreement before adjudication: pooled Cohen's kappa 0.884, 46 disagreements resolved.

## Overall

| Extractor | Micro-F1 (95% CI) | Macro-F1 | Max subgroup F1 gap | Flagged attributes |
|---|---|---|---|---|
| rules | 0.667 (0.603 to 0.720) | 0.652 | 0.090 | none |
| tfidf | 0.862 (0.823 to 0.895) | 0.871 | 0.091 | none |

## Micro-F1 by insurance

| Extractor | Medicaid | Medicare | Private | Self-pay | Gap (95% CI) |
|---|---|---|---|---|---|
| rules | 0.643 | 0.690 | 0.733 | n=21, too few | 0.090 (-0.107 to 0.259) |
| tfidf | 0.865 | 0.835 | 0.774 | n=21, too few | 0.091 (-0.062 to 0.294) |

## Micro-F1 by race

| Extractor | Asian | Black | Hispanic | Other | White | Gap (95% CI) |
|---|---|---|---|---|---|---|
| rules | n=18, too few | 0.609 | n=25, too few | n=19, too few | 0.682 | 0.073 (-0.088 to 0.241) |
| tfidf | n=18, too few | 0.884 | n=25, too few | n=19, too few | 0.820 | 0.064 (-0.023 to 0.149) |

## Micro-F1 by sex

| Extractor | F | M | Gap (95% CI) |
|---|---|---|---|
| rules | 0.704 | 0.622 | 0.082 (-0.036 to 0.196) |
| tfidf | 0.863 | 0.860 | 0.002 (-0.067 to 0.079) |

## F1 by label

| Extractor | housing_instability | food_insecurity | transportation_barrier | unemployment | social_isolation | substance_use |
|---|---|---|---|---|---|---|
| rules | 0.667 | 0.769 | 0.625 | 0.514 | 0.621 | 0.717 |
| tfidf | 0.880 | 0.915 | 0.900 | 0.917 | 0.806 | 0.808 |

## Mechanism check (synthetic only): micro-F1 by documentation style

| Extractor | Style A (explicit) | Style B (indirect) |
|---|---|---|
| rules | 0.800 | 0.539 |
| tfidf | 0.857 | 0.865 |
