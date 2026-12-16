# Annotation protocol (v1)

Two annotators label every note in the gold set independently, then disagreements
are adjudicated. The label definitions are in `src/sdoh_audit/labels.py`. The rules,
this protocol and the LLM prompt all use those same definitions.

## Unit and scale

- Unit: one discharge note. Each of the 6 labels is 0 or 1 for the note as a whole.
- A label is 1 if **any** sentence in the note supports it under the rules below.

## Decision rules

| Situation | Label | Example |
|---|---|---|
| Current problem for the patient | 1 | "couch surfing w/ friends since May" |
| Negated | 0 | "Denies tobacco use." / "Screened negative for food insecurity." |
| Past and resolved | 0 | "Former smoker, quit 10 years ago." |
| Someone else's problem | 0 | "Father drinks heavily." |
| Planned screening, no result | 0 | "SW to assess housing." |
| Conflicting statements | Most recent or most specific statement wins; note it in `comment` | |
| Retired, or receiving disability | `unemployment` = 0 | "Retired postal worker." |
| Social drinking within guidelines | `substance_use` = 0 | "1-2 glasses of wine per month." |

## Procedure

1. Read `docs/data_governance.md` and confirm your CITI training and PhysioNet
   credentialing are current. Annotate only on an approved machine.
2. Calibration: both annotators label the same 10 practice notes and discuss
   every difference. Continue only when each scores at least 9/10 against the
   adjudicated practice labels.
3. Label independently in `data/annotation/annotator_A.csv` and `annotator_B.csv`.
   Do not discuss notes until both sheets are complete.
4. Run `python -m sdoh_audit.annotate agreement`. Report pooled and per-label
   Cohen's kappa. A per-label kappa below 0.6 means that definition needs work
   before results are trusted.
5. A third person (or both annotators together, recorded as such) fills the
   `final` column of `adjudication.csv` using this protocol.
6. Run `python -m sdoh_audit.annotate adjudicate` to write `gold.csv`.
7. Record the protocol version, the dates and any deviations in the research log.
   Deviations are reported, never silently corrected.
