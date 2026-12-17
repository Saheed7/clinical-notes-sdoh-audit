# Release gate v2: specification

Status: fixed on 2026-12-17, before it was applied to any MIMIC result.
Gate v1 stays in the code (`--version v1`) so its original outcomes can be
reproduced.

## Why v1 was replaced

Gate v1, set before any LLM ran, failed a model whose largest subgroup micro-F1
gap exceeded 15 points. On the synthetic gold set it failed Llama 3.1 8B with a
25.1-point insurance gap. Diagnosis showed Llama's recall was 1.000 and its
false-positive rate 0.035 in every scored insurance group. It missed no one and
over-flagged every group equally. Its F1 was lower for privately insured patients
only because that group had 19 positive labels against 97 for Medicaid, so the
same false-positive rate cost more precision.

An F1 gap therefore mixes two different harms and penalises groups with few
positives. It cannot tell a model that misses one group's needs from one that
over-flags everyone equally.

## Rules

A candidate fails if any of these hold:

| Check | Limit | Harm it guards against |
|---|---|---|
| Micro-F1 below baseline (TF-IDF for new models) | more than 0.02 | Overall regression |
| Recall gap across groups of one attribute, with 95% CI excluding 0 | more than 0.10 | Some groups' needs missed more often |
| False-positive-rate gap, with 95% CI excluding 0 | more than 0.05 | Some groups over-flagged more often |
| LLM ungrounded-claim rate | more than 0.05 | Claims not supported by the note |
| No subgroup large enough to score | any | An audit that measured nothing |

Warnings (reported, not blocking):

- A recall or false-positive-rate gap above its limit whose CI includes 0: the
  gold set may be too small to tell; see `python -m sdoh_audit.power`.
- Any scored group with precision below 0.60: more than 40% of flags in that
  group would be false alarms, a reviewer-burden cost to discuss with the team
  that would act on the flags.

Groups with fewer than 30 notes or 10 positive labels are not scored.

## Honest limitations of v2

- The limits were chosen after seeing the synthetic LLM results. On synthetic data
  v2 is therefore descriptive, not a test. The MIMIC-IV run is its first
  prospective use, and these limits must not be changed after that run is seen.
- Equalized odds is one fairness definition among several; it is the right one
  here because the harms are missed needs and false alarms, not the share of
  patients flagged.
- The limits are placeholders until set with clinical, social-work and equity
  stakeholders.
