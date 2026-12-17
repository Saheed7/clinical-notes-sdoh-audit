# Clinical Notes SDoH Audit

**Bias-audited extraction of social determinants of health (SDoH) from hospital
discharge notes: rules vs. a supervised baseline vs. local LLMs, with a subgroup
fairness audit, statistical power analysis and a release gate.**

[![CI](https://github.com/Saheed7/clinical-notes-sdoh-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Saheed7/clinical-notes-sdoh-audit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Do LLMs find social needs in clinical notes equally well for every patient group? A reproducible fairness audit with local LLMs, statistical power analysis and a release gate.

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
mentions use wording the training pool never saw. LLMs ran locally through Ollama.

| Extractor | Micro-F1 (95% CI) | Difference vs TF-IDF, paired (95% CI) | Insurance F1 gap (95% CI) | Gate v1 |
|---|---|---|---|---|
| Rules (lexicon + negation) | 0.667 (0.603 to 0.720) | -0.195 (-0.257 to -0.140) | 0.090 (-0.107 to 0.259) | |
| TF-IDF + logistic regression | 0.862 (0.823 to 0.895) | reference | 0.091 (-0.062 to 0.294) | pass |
| Llama 3.1 8B | 0.888 (0.854 to 0.916) | +0.026 (-0.018 to +0.074), p = 0.25 | **0.251 (0.112 to 0.413)** | **fail** |
| Qwen 2.5 7B | 0.897 (0.864 to 0.925) | +0.035 (-0.012 to +0.083), p = 0.15 | 0.138 (0.001 to 0.324) | pass |

Full tables: [`results/synthetic/results.md`](results/synthetic/results.md).

### Findings

1. **LLMs read informal notes; rules do not.** The planted mechanism makes indirect,
   abbreviated documentation ("SNAP ran out mid month, pt skipping meals") more
   common for Medicaid and self-pay patients. On those notes, rules score 0.539;
   Llama 0.874, Qwen 0.871 and TF-IDF 0.865.

2. **The LLMs are not significantly better than a TF-IDF baseline.** On the same
   300 notes, a paired bootstrap puts both differences within noise. A simple
   supervised model is a strong comparator when in-domain labels exist.

3. **The flagged LLM "bias" is a base-rate effect, not missed patients.** Llama's
   recall is 1.000 and its false-positive rate 0.035 in every scored insurance
   group, so it misses no one and over-flags every group equally. Only precision
   falls, tracking how many real needs each group has:

   | Insurance | Positive labels | Llama precision | Llama recall | Llama false-positive rate |
   |---|---|---|---|---|
   | Medicaid | 97 | 0.890 | 1.000 | 0.035 |
   | Medicare | 74 | 0.763 | 1.000 | 0.035 |
   | Private | 19 | 0.528 | 1.000 | 0.035 |

   By equalized odds (equal recall and equal false-positive rate) Llama is fair
   here; its F1 gap comes from prevalence. The cost is still real: about half of
   its flags for privately insured patients would send a reviewer after a need
   that is not there.

4. **Qwen over-flags less.** It made 222 positive claims against 218 true labels
   (Llama: 272), with false-positive rates of 0.8 to 2.0%. Its lower Private recall
   (0.789) rests on 19 labels, about 4 misses, so it is weak evidence either way.

5. **Grounding held.** 1 of 272 (Llama) and 3 of 222 (Qwen) positive claims quoted
   evidence not found in the note and were dropped; there were 0 parse errors.

6. **A 300-note audit is underpowered.** Repeating the audit on 40 independently
   generated gold sets per size shows how often it detects the planted insurance
   gap in the rules extractor:

   | Annotated notes | Power to detect the planted gap | Median gap |
   |---|---|---|
   | 300 | 60% | 0.163 |
   | 600 | 85% | 0.197 |
   | 1,000 | 92% | 0.186 |
   | 2,000 | 100% | 0.176 |

### What this changed: gate v2

Gate v1 was set before any LLM ran, and it blocks a model whose subgroup F1 gap
exceeds 15 points. It failed Llama, and that result stays on record
(`--version v1` reproduces it). The diagnosis shows the F1 gap is the wrong
release criterion: it cannot separate a model that misses one group's needs from
one that over-flags everyone equally, and it penalises groups with few positives.

Gate v2, now the default, checks equalized odds instead. It fails a model when
the gap in **recall** (missed needs) exceeds 10 points or the gap in
**false-positive rate** (false alarms) exceeds 5 points, in either case only if
the 95% CI excludes zero. It warns when a gap is large but not significant, and
when any group's precision falls below 0.60, so reviewer burden stays visible.
Specification and limitations: [`docs/gate_v2.md`](docs/gate_v2.md). Its limits
were chosen after seeing the synthetic results, so the MIMIC run is its first
real test.

On the synthetic gold set, v2 passes rules and TF-IDF. For the rules it warns of
a 10.5-point recall gap against Medicaid patients (95% CI -0.111 to 0.327): the
planted bias, visible but not significant at 300 notes, as the power analysis
predicts.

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
          compare:  paired bootstrap of every extractor against TF-IDF
          gate v2:  fail on F1 drop > 2 pts, significant recall gap > 10 pts,
                    significant false-positive-rate gap > 5 pts, ungrounded rate > 5%
                    (v1, kept for the record: subgroup F1 gap > 15 pts)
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

pytest -q                                   # 37 tests, about 2 seconds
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
   python -m sdoh_audit.gate --candidate results/synthetic/metrics.json --extractor llm:llama3.1:8b --version v1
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
  gate.py            CI release gate (v2 equalized odds; v1 kept with --version v1)
  report.py          metrics.json to results.md
configs/default.yaml
baselines/reference_metrics.json
docs/                annotation protocol, data governance, model card, gate v2 spec
tests/               37 tests: rules, LLM guard and grounding, metrics, workflow
```

## Limitations

- **Synthetic first.** The planted mechanism is simple and known; real notes
  will mix many mechanisms. The MIMIC run is the real test.
- **Synthetic negatives are too easy.** Rules and TF-IDF reach precision 1.000
  because the generator's "not a need" sentences come from a small fixed set the
  TF-IDF model saw in training. Expect more false positives on real notes.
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
