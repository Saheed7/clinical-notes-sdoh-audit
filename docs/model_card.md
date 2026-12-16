# Model card: SDoH extraction from discharge notes

Fill in the bracketed fields after the MIMIC run. Synthetic results are in
`results/synthetic/results.md`.

## Intended use

- **Use:** research on how well automated methods find social determinants of
  health (SDoH) in discharge notes, and whether that performance is equal across
  patient groups.
- **Not for:** individual patient decisions, eligibility, triage or any clinical
  action. Outputs are signals for expert review.

## Models compared

| Extractor | Description |
|---|---|
| rules | Lexicon from the label definitions with negation, historical and family-member context rules |
| tfidf | TF-IDF unigrams and bigrams, one balanced logistic regression per label |
| llm:[model] | Local open-weight LLM via Ollama, JSON-schema output, evidence must be a verbatim quote |

## Data

- **Synthetic:** 2,000 generated notes (300 gold), seeded, with a planted
  documentation-style shift tied to insurance.
- **MIMIC-IV-Note:** [N] discharge notes sampled by salted hash; [300] annotated by
  2 annotators (pooled kappa [x]), stratified by insurance.

## Metrics

Micro-F1 with a 95% bootstrap CI; per-label precision, recall and F1; micro-F1
and recall by sex, race and insurance. A subgroup gap is flagged when it exceeds
5 points AND its 95% CI excludes zero. For LLMs, also the ungrounded-claim rate.

## Results on MIMIC

| Extractor | Micro-F1 (95% CI) | Max subgroup gap | Ungrounded rate |
|---|---|---|---|
| [ ] | [ ] | [ ] | [ ] |

## Known limitations

- 300 annotated notes give limited power for subgroup gaps: on synthetic data
  they detect the planted insurance gap only 60% of the time
  (`python -m sdoh_audit.power`). Small groups (under 30 notes) are not scored.
- Note-level labels: no span-level evaluation of evidence quality beyond the
  verbatim check.
- MIMIC comes from one academic medical center; performance on other sites,
  note types and documentation styles is unknown.
- Race and insurance in MIMIC are administrative fields with known errors and
  coarse categories.

## Reporting checklist (TRIPOD+AI, abridged)

| Item | Where |
|---|---|
| Source of data, eligibility, dates | Data section; `mimic.py` |
| Outcome definition (labels) | `labels.py`; `annotation_protocol.md` |
| Sample size rationale | `power.py` results |
| Missing data handling | Notes without demographics are kept with group "Unknown"/"Other" |
| Model specification | Models compared; `configs/default.yaml` |
| Performance with uncertainty | Metrics; bootstrap CIs |
| Fairness assessment | Subgroup audit |
| Limitations and intended use | Sections above |
| Code availability | This repository |
