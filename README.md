# Clinical Notes SDoH Audit

**Bias-audited extraction of social determinants of health (SDoH) from hospital
discharge notes: rules vs. a supervised baseline vs. local LLMs, with a subgroup
fairness audit, statistical power analysis and a release gate.**

[![CI](https://github.com/Saheed7/clinical-notes-sdoh-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Saheed7/clinical-notes-sdoh-audit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Housing instability, food insecurity, transportation barriers, unemployment,
social isolation and substance use shape outcomes, yet they are rarely coded.
They live in free text. Extracting them automatically is useful only if the
extractor works **equally well for every patient group**. A model that finds
"Patient is homeless." but misses "pt couch surfing w/ friends" will under-count
need in exactly the populations where documentation is most informal.

This project measures that risk. Its thesis: **an overall F1 score can hide an
equity gap, and a 300-note audit may be too small to see it.**

> **Data:** everything in this repository runs on seeded synthetic notes, so the
> pipeline, tests and CI work in public. The same code runs on MIMIC-IV-Note on a
> credentialed machine (see [MIMIC workflow](#mimic-iv-note-workflow)). Synthetic
> numbers demonstrate the method; they are not a benchmark.

---

## Results (synthetic, seed 7)

Gold set: 300 notes, 218 positive labels, labelled by two simulated annotators
(pooled Cohen's kappa 0.884 before adjudication). A quarter of the gold-set SDoH
mentions use wording the training pool never saw.

| Extractor | Micro-F1 (95% CI) | Macro-F1 | Insurance F1 gap (95% CI) |
|---|---|---|---|
| Rules (lexicon + negation) | 0.667 (0.603 to 0.720) | 0.652 | 0.090 (-0.107 to 0.259) |
| TF-IDF + logistic regression | 0.862 (0.823 to 0.895) | 0.871 | 0.091 (-0.062 to 0.294) |
| Llama 3.1 8B (local) | *run it: see below* | | |
| Qwen 2.5 7B (local) | *run it: see below* | | |

**Why the rules fail.** The generator plants one mechanism: notes written in an
indirect, abbreviated style ("SNAP ran out mid month, pt skipping meals") are more
common for Medicaid and self-pay patients. The rules score 0.800 on explicit notes
and 0.539 on indirect notes; TF-IDF scores 0.857 and 0.865.

**Why the audit did not flag it.** The rules' insurance gap is 9 points, but with
about 80 notes per group its 95% CI crosses zero, so the audit correctly declines
to call it significant. To size a real annotation budget, the power analysis
repeats the audit on 40 independently generated gold sets per size:

| Annotated notes | Power to detect the planted insurance gap | Median gap |
|---|---|---|
| 300 | 60% | 0.163 |
| 600 | 85% | 0.197 |
| 1,000 | 92% | 0.186 |
| 2,000 | 100% | 0.176 |

A 300-note gold set, a common size in published SDoH studies, would miss this
bias 4 times in 10. Full tables: [`results/synthetic/results.md`](results/synthetic/results.md).

## How it works

```
 notes ──► gold set (2 annotators ─► kappa ─► adjudication)
   │
   ├──► rules: lexicon from the label definitions + negation / historical / family rules
   ├──► TF-IDF: 1-2 grams, one balanced logistic regression per label
   └──► LLM (Ollama, local only): JSON-schema output, every positive needs a verbatim quote
                                    │
                                    ▼
          evaluate: micro/macro F1 + bootstrap CI, per label
          audit:    F1 and recall by sex, race, insurance; gap + bootstrap CI
                    flag only if gap > 5 points AND CI excludes 0
          gate:     fail on F1 drop > 2 pts, subgroup gap > 15 pts, ungrounded rate > 5%
```

**Design decisions**

| Decision | Why |
|---|---|
| One written label standard (`labels.py`) | Rules, annotation protocol and LLM prompt all use the same definitions, so disagreements are about methods, not definitions |
| Held-out phrasing in the gold set | Without it TF-IDF memorised the training phrases and scored 0.998, an unbelievable number. Real notes are always more varied than training data |
| Gap CI on best-minus-worst group | A raw max-minus-min gap is always positive and rewards noise; the bootstrap CI shows whether a gap is real |
| Small groups reported, not scored | Groups under 30 notes or 10 positives print "too few" instead of a misleading F1 |
| Evidence grounding for the LLM | A positive label survives only if its quoted evidence appears verbatim in the note; ungrounded claims are dropped and counted |
| Local LLM only for MIMIC | The PhysioNet DUA forbids sending credentialed data to third-party services; the code refuses non-local endpoints |
| Gate falls back to TF-IDF | A new model with no recorded baseline must at least match TF-IDF to pass |

## Quickstart (Windows, VS Code, conda)

```bash
git clone https://github.com/Saheed7/clinical-notes-sdoh-audit.git
cd clinical-notes-sdoh-audit
conda create -n sdoh python=3.11 -y
conda activate sdoh
pip install -e ".[dev]"

pytest -q                                   # 33 tests, about 2 seconds
python -m sdoh_audit.experiment             # rules + TF-IDF on synthetic data
python -m sdoh_audit.gate --candidate results/synthetic/metrics.json --extractor tfidf
python -m sdoh_audit.power --reps 40        # about 1 minute
```

In VS Code, choose the `sdoh` interpreter (Ctrl+Shift+P, "Python: Select
Interpreter"); the Testing panel picks up the tests automatically.

### Add local LLMs (Ollama)

1. Install Ollama from ollama.com and start it.
2. Pull the models (about 5 GB each):
   ```bash
   ollama pull llama3.1:8b
   ollama pull qwen2.5:7b
   ```
3. Run them; responses are cached in `data/cache/`, so reruns are free:
   ```bash
   python -m sdoh_audit.experiment --llm llama3.1:8b --llm qwen2.5:7b
   python -m sdoh_audit.gate --candidate results/synthetic/metrics.json --extractor llm:llama3.1:8b
   ```
   Expect a few seconds per synthetic note on a laptop CPU, longer for real
   discharge notes; a GPU is much faster. The first run of 300 notes per model can
   take 30 to 90 minutes on CPU.
   Then paste the LLM rows into the results table above.

Optional experiment tracking: `pip install -e ".[mlflow]"`, rerun, then `mlflow ui`.

## MIMIC-IV-Note workflow

Requires PhysioNet credentialing, CITI training and the data use agreements for
MIMIC-IV and MIMIC-IV-Note. Read [`docs/data_governance.md`](docs/data_governance.md) first.

```bash
# 1. Place the downloads under data/mimic/ (git-ignored):
#    data/mimic/note/discharge.csv.gz
#    data/mimic/hosp/patients.csv.gz
#    data/mimic/hosp/admissions.csv.gz

# 2. Sample 2,000 notes and choose 300 for annotation, stratified by insurance
python -m sdoh_audit.experiment --source mimic prepare

# 3. Annotate (docs/annotation_protocol.md)
python -m sdoh_audit.annotate export --sample data/interim/annotation_sample.csv
python -m sdoh_audit.annotate agreement
python -m sdoh_audit.annotate adjudicate

# 4. Evaluate; results land in results/mimic/ (git-ignored, metrics only)
python -m sdoh_audit.experiment --source mimic --llm llama3.1:8b --llm qwen2.5:7b
```

On MIMIC, TF-IDF is scored with 5-fold cross-validation over the annotated notes,
since unannotated notes have no labels. Given the power analysis, consider
annotating 600 notes if your time allows.

## Repository layout

```
src/sdoh_audit/
  labels.py          label schema and written definitions
  synth.py           synthetic notes with a planted documentation shift
  mimic.py           streaming, hash-based MIMIC-IV-Note sampler
  annotate.py        export sheets, Cohen's kappa, adjudication
  extractors/
    rules.py         lexicon + negation / historical / family rules
    tfidf.py         TF-IDF + logistic regression (fit or cross-validated)
    llm.py           Ollama client, JSON schema, grounding, cache, local-only guard
  evaluate.py        F1, bootstrap CIs, subgroup audit, kappa
  experiment.py      runs everything, writes results/, optional MLflow
  power.py           annotation-size power analysis
  gate.py            CI release gate
  report.py          metrics.json to results.md
configs/default.yaml
baselines/reference_metrics.json
docs/                annotation protocol, data governance, model card
tests/               33 tests: rules, LLM guard and grounding, metrics, workflow
```

## Limitations

- **Synthetic first.** The planted mechanism is simple and known; real notes
  will mix many mechanisms. The MIMIC run is the real test.
- **Note-level labels.** Evidence quality is checked only as a verbatim match,
  not against annotated spans.
- **Coarse demographics.** MIMIC race and insurance are administrative fields with
  known errors; groups under 30 notes are not scored.
- **One site.** MIMIC comes from one academic medical center.

## Responsible use

Outputs are signals for research and expert review, not inputs to individual
care, eligibility or triage decisions. See [`docs/model_card.md`](docs/model_card.md).

## Author

**Yakub Kayode Saheed, Ph.D.**, AI/ML scientist ·
[GitHub](https://github.com/Saheed7) ·
[Google Scholar](https://scholar.google.com/citations?user=faYh6iIAAAAJ) ·
[Portfolio](https://saheed7.github.io)

## License

MIT, see [LICENSE](LICENSE).
