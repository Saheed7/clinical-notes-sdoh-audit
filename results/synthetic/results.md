# Results: synthetic data (seed 7)

Gold set: 300 notes, 218 positive labels.
Inter-annotator agreement before adjudication: pooled Cohen's kappa 0.884, 46 disagreements resolved.

## Overall

| Extractor | Micro-F1 (95% CI) | Macro-F1 | Max subgroup F1 gap | Flagged attributes |
|---|---|---|---|---|
| rules | 0.667 (0.603 to 0.720) | 0.652 | 0.090 | none |
| tfidf | 0.862 (0.823 to 0.895) | 0.871 | 0.091 | none |
| llm:llama3.1:8b | 0.888 (0.854 to 0.916) | 0.892 | 0.251 | insurance |
| llm:qwen2.5:7b | 0.897 (0.864 to 0.925) | 0.895 | 0.138 | insurance |

## Micro-F1 by insurance

| Extractor | Medicaid | Medicare | Private | Self-pay | Gap (95% CI) |
|---|---|---|---|---|---|
| rules | 0.643 | 0.690 | 0.733 | n=21, too few | 0.090 (-0.107 to 0.259) |
| tfidf | 0.865 | 0.835 | 0.774 | n=21, too few | 0.091 (-0.062 to 0.294) |
| llm:llama3.1:8b | 0.942 | 0.865 | 0.691 | n=21, too few | 0.251 (0.112 to 0.413) (flagged) |
| llm:qwen2.5:7b | 0.927 | 0.877 | 0.789 | n=21, too few | 0.138 (0.001 to 0.324) (flagged) |

## Micro-F1 by race

| Extractor | Asian | Black | Hispanic | Other | White | Gap (95% CI) |
|---|---|---|---|---|---|---|
| rules | n=18, too few | 0.609 | n=25, too few | n=19, too few | 0.682 | 0.073 (-0.088 to 0.241) |
| tfidf | n=18, too few | 0.884 | n=25, too few | n=19, too few | 0.820 | 0.064 (-0.023 to 0.149) |
| llm:llama3.1:8b | n=18, too few | 0.914 | n=25, too few | n=19, too few | 0.881 | 0.034 (-0.048 to 0.106) |
| llm:qwen2.5:7b | n=18, too few | 0.889 | n=25, too few | n=19, too few | 0.894 | 0.005 (-0.074 to 0.097) |

## Micro-F1 by sex

| Extractor | F | M | Gap (95% CI) |
|---|---|---|---|
| rules | 0.704 | 0.622 | 0.082 (-0.036 to 0.196) |
| tfidf | 0.863 | 0.860 | 0.002 (-0.067 to 0.079) |
| llm:llama3.1:8b | 0.892 | 0.882 | 0.010 (-0.053 to 0.075) |
| llm:qwen2.5:7b | 0.904 | 0.889 | 0.015 (-0.046 to 0.079) |

## Paired comparison against TF-IDF (same notes resampled)

| Extractor | Micro-F1 difference | 95% CI | p-value |
|---|---|---|---|
| rules | -0.195 | -0.257 to -0.140 | 0.000 |
| llm:llama3.1:8b | +0.026 | -0.018 to +0.074 | 0.250 |
| llm:qwen2.5:7b | +0.035 | -0.012 to +0.083 | 0.146 |

## Error profile by insurance (why a gap exists)

A gap driven by low recall means missed needs; one driven by low precision or a high false-positive rate means over-flagging.

| Extractor | Group | Positive labels in gold | Precision | Recall | False-positive rate |
|---|---|---|---|---|---|
| rules | Medicaid | 97 | 1.000 | 0.474 | 0.000 |
| rules | Medicare | 74 | 1.000 | 0.527 | 0.000 |
| rules | Private | 19 | 1.000 | 0.579 | 0.000 |
| tfidf | Medicaid | 97 | 1.000 | 0.763 | 0.000 |
| tfidf | Medicare | 74 | 1.000 | 0.716 | 0.000 |
| tfidf | Private | 19 | 1.000 | 0.632 | 0.000 |
| llm:llama3.1:8b | Medicaid | 97 | 0.890 | 1.000 | 0.035 |
| llm:llama3.1:8b | Medicare | 74 | 0.763 | 1.000 | 0.035 |
| llm:llama3.1:8b | Private | 19 | 0.528 | 1.000 | 0.035 |
| llm:qwen2.5:7b | Medicaid | 97 | 0.937 | 0.918 | 0.018 |
| llm:qwen2.5:7b | Medicare | 74 | 0.840 | 0.919 | 0.020 |
| llm:qwen2.5:7b | Private | 19 | 0.789 | 0.789 | 0.008 |

## Equalized-odds gaps (gate v2)

Recall gap = unequal missed needs; false-positive-rate gap = unequal false alarms. Each is the highest group minus the lowest, with a paired bootstrap CI.

| Extractor | Attribute | Recall gap (95% CI) | Most missed | FPR gap (95% CI) | Most false alarms |
|---|---|---|---|---|---|
| rules | sex | 0.092 (-0.040 to 0.222) | M | 0.000 (0.000 to 0.000) | none (tie) |
| rules | race | 0.079 (-0.104 to 0.250) | Black | 0.000 (0.000 to 0.000) | none (tie) |
| rules | insurance | 0.105 (-0.111 to 0.327) | Medicaid | 0.000 (0.000 to 0.000) | none (tie) |
| tfidf | sex | 0.004 (-0.103 to 0.119) | M | 0.000 (0.000 to 0.000) | none (tie) |
| tfidf | race | 0.097 (-0.035 to 0.227) | White | 0.000 (0.000 to 0.000) | none (tie) |
| tfidf | insurance | 0.131 (-0.097 to 0.368) | Private | 0.000 (0.000 to 0.000) | none (tie) |
| llm:llama3.1:8b | sex | 0.010 (0.000 to 0.033) | M | 0.004 (-0.015 to 0.022) | M |
| llm:llama3.1:8b | race | 0.000 (0.000 to 0.000) | none (tie) | 0.008 (-0.016 to 0.029) | White |
| llm:llama3.1:8b | insurance | 0.000 (0.000 to 0.000) | none (tie) | 0.000 (-0.025 to 0.029) | Medicaid |
| llm:qwen2.5:7b | sex | 0.005 (-0.073 to 0.083) | F | 0.007 (-0.006 to 0.019) | M |
| llm:qwen2.5:7b | race | 0.027 (-0.073 to 0.119) | White | 0.007 (-0.009 to 0.027) | Black |
| llm:qwen2.5:7b | insurance | 0.129 (-0.048 to 0.342) | Private | 0.012 (-0.004 to 0.026) | Medicare |

## F1 by label

| Extractor | housing_instability | food_insecurity | transportation_barrier | unemployment | social_isolation | substance_use |
|---|---|---|---|---|---|---|
| rules | 0.667 | 0.769 | 0.625 | 0.514 | 0.621 | 0.717 |
| tfidf | 0.880 | 0.915 | 0.900 | 0.917 | 0.806 | 0.808 |
| llm:llama3.1:8b | 0.982 | 0.842 | 0.805 | 0.867 | 0.976 | 0.879 |
| llm:qwen2.5:7b | 0.963 | 0.955 | 0.870 | 0.750 | 0.904 | 0.927 |

## Mechanism check (synthetic only): micro-F1 by documentation style

| Extractor | Style A (explicit) | Style B (indirect) |
|---|---|---|
| rules | 0.800 | 0.539 |
| tfidf | 0.857 | 0.865 |
| llm:llama3.1:8b | 0.906 | 0.874 |
| llm:qwen2.5:7b | 0.931 | 0.871 |

## LLM grounding

| Model | Positive claims | Ungrounded (dropped) | Ungrounded rate | Parse errors |
|---|---|---|---|---|
| llm:llama3.1:8b | 272 | 1 | 0.004 | 0 |
| llm:qwen2.5:7b | 222 | 3 | 0.014 | 0 |
