# Data governance

This repository is public. MIMIC-IV and MIMIC-IV-Note are not. The code is built
so the two never meet in Git.

## Access

MIMIC-IV-Note is credentialed data on PhysioNet. To use it you need a PhysioNet
account, completed CITI "Data or Specimens Only Research" training, an approved
credentialing application, and a signed data use agreement (DUA) for the dataset.
Read the DUA yourself; this summary does not replace it.

## Rules this code enforces

| Rule | How it is enforced |
|---|---|
| Data stays on the credentialed user's machine | `data/` and `results/mimic/` are in `.gitignore` |
| No sharing with third parties, including online AI services | `LLMExtractor` raises `DataUseViolation` for any non-local endpoint when `--source mimic` |
| No note text in shareable outputs | `results/` holds metrics only; a test asserts no note text appears in results |
| LLM outputs are kept with the data | The LLM cache lives in `data/cache/` (git-ignored) |
| Reproducibility without redistribution | Sampling uses a salted hash of `note_id`, so anyone with access regenerates the same sample from the config |

## Relation to HIPAA and GDPR

MIMIC is de-identified under the HIPAA Safe Harbor method, but the DUA still
forbids re-identification attempts and redistribution. Treat the notes with the
same care as identifiable data: least access, local processing, minimum
necessary text sent to any model.

The same controls map onto GDPR principles if the method is applied to European
data: purpose limitation (SDoH research only), data minimisation (truncated notes,
metrics-only outputs) and integrity and confidentiality (local processing, no
third-party transfer). Health data is special-category data under GDPR Article 9,
so a real deployment would also need a lawful basis and a DPIA.

## Before pushing

```bash
git status          # data/ and results/mimic/ must not appear
pytest -q           # includes the no-text-in-results check
```
