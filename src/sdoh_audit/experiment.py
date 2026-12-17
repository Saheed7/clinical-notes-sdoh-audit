"""Run every extractor on the gold-labelled notes, audit, and write results.

    python -m sdoh_audit.experiment                       # synthetic, rules + tfidf
    python -m sdoh_audit.experiment --llm llama3.1:8b     # add a local LLM (Ollama)
    python -m sdoh_audit.experiment --source mimic prepare  # sample MIMIC notes for annotation
    python -m sdoh_audit.experiment --source mimic --llm llama3.1:8b

Synthetic results go to results/synthetic/ (committed). MIMIC results go to
results/mimic/ (git-ignored) and never contain note text.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import yaml

from . import annotate, synth
from .evaluate import evaluate, micro_f1, paired_bootstrap
from .extractors import LLMExtractor, RulesExtractor, TfidfExtractor
from .labels import LABELS
from .report import write_report


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


# data -----------------------------------------------------------------------
def synthetic_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    seed, sc = cfg["seed"], cfg["synthetic"]
    k = sc["n_annotated"]
    gold_notes = synth.generate(k, seed, heldout_prob=sc["heldout_prob"], prefix="GOLD")
    pool_notes = synth.generate(sc["n_notes"] - k, seed + 100, heldout_prob=0.0, prefix="POOL")

    def frame(notes):
        return pd.DataFrame([{"note_id": n.note_id, "text": n.text, "sex": n.sex, "race": n.race,
                              "insurance": n.insurance, "style": n.style, **n.labels} for n in notes])

    gold_df, pool = frame(gold_notes), frame(pool_notes)
    ann_notes = gold_notes

    # Two simulated annotators, then adjudication against the written standard.
    a = pd.DataFrame.from_dict(synth.simulate_annotator(ann_notes, seed + 1), orient="index")
    b = pd.DataFrame.from_dict(synth.simulate_annotator(ann_notes, seed + 2), orient="index")
    a, b = a.rename_axis("note_id").reset_index(), b.rename_axis("note_id").reset_index()
    stats, disagreements = annotate.agreement(a, b)
    truth = gold_df.set_index("note_id")
    disagreements["final"] = [truth.at[r.note_id, r.label] for r in disagreements.itertuples()]
    adjudicated = annotate.adjudicate(a, disagreements)
    gold = gold_df.drop(columns=LABELS).merge(adjudicated, on="note_id")
    return gold, pool.reset_index(drop=True), stats


def mimic_data(cfg: dict) -> tuple[pd.DataFrame, None, dict]:
    sample = pd.read_csv(cfg["mimic"]["annotation_sample"])
    gold_labels = pd.read_csv(cfg["mimic"]["gold"])
    gold = sample.merge(gold_labels, on="note_id", how="inner")
    agreement_path = Path(cfg["mimic"]["agreement"])
    stats = json.loads(agreement_path.read_text()) if agreement_path.exists() else {}
    return gold, None, stats


def prepare_mimic(cfg: dict) -> None:
    from .mimic import pick_for_annotation, sample_discharge_notes

    m = cfg["mimic"]
    df = sample_discharge_notes(m["dir"], m["n_notes"], cfg["seed"])
    Path(m["notes_sample"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(m["notes_sample"], index=False)
    ann = pick_for_annotation(df, m["n_annotated"], cfg["seed"])
    ann.to_csv(m["annotation_sample"], index=False)
    print(f"Sampled {len(df)} notes; {len(ann)} selected for annotation -> {m['annotation_sample']}")
    print(ann["insurance"].value_counts().to_string())


# run ------------------------------------------------------------------------
def run(cfg: dict, source: str, llm_models: list[str]) -> dict:
    gold, pool, agreement_stats = synthetic_data(cfg) if source == "synthetic" else mimic_data(cfg)
    ev = cfg["evaluation"]
    results: dict = {"source": source, "seed": cfg["seed"], "agreement": agreement_stats,
                     "extractors": {}}

    preds: dict[str, pd.DataFrame] = {}
    preds["rules"] = RulesExtractor().predict(gold)
    tfidf = TfidfExtractor(cfg["seed"])
    preds["tfidf"] = tfidf.fit(pool).predict(gold) if pool is not None else tfidf.cross_val_predict(gold)

    llm_stats = {}
    for model in llm_models:
        ext = LLMExtractor(model=model, base_url=cfg["llm"]["base_url"], source=source,
                           max_chars=cfg["llm"]["max_chars"], seed=cfg["seed"])
        preds[ext.name] = ext.predict(gold)
        llm_stats[ext.name] = dict(ext.stats)

    for name, pred in preds.items():
        metrics = evaluate(gold, pred, ev["n_boot"], cfg["seed"], ev["min_n"], ev["min_pos"],
                           ev["gap_threshold"])
        if name in llm_stats:
            s = llm_stats[name]
            s["ungrounded_rate"] = (s["ungrounded_dropped"] / s["positive_claims"]
                                    if s["positive_claims"] else 0.0)
            metrics["llm"] = s
        if "style" in gold.columns:  # synthetic only: show the planted mechanism
            p = pred.set_index("note_id").loc[gold["note_id"]]
            metrics["by_documentation_style"] = {
                style: micro_f1(g[LABELS].to_numpy(), p.loc[g["note_id"], LABELS].to_numpy())
                for style, g in gold.groupby("style")
            }
        results["extractors"][name] = metrics

    # Paired comparison of every extractor against the TF-IDF reference.
    G = gold[LABELS].to_numpy()
    aligned = {n: p.set_index("note_id").loc[gold["note_id"], LABELS].to_numpy() for n, p in preds.items()}
    results["comparisons_vs_tfidf"] = {
        name: paired_bootstrap(G, aligned[name], aligned["tfidf"], ev["n_boot"], cfg["seed"])
        for name in preds if name != "tfidf"
    }
    return results


def _clean(obj):
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def log_mlflow(results: dict, out_dir: Path) -> None:
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_experiment(f"sdoh-audit-{results['source']}")
    for name, m in results["extractors"].items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"extractor": name, "seed": results["seed"], "source": results["source"]})
            mlflow.log_metrics({"micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"],
                                "max_subgroup_f1_gap": m["max_subgroup_f1_gap"]})
            mlflow.log_artifact(str(out_dir / "metrics.json"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", choices=["synthetic", "mimic"], default="synthetic")
    ap.add_argument("--llm", action="append", default=[], help="Ollama model tag; repeatable")
    ap.add_argument("action", nargs="?", default="run", choices=["run", "prepare"])
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.action == "prepare":
        if args.source != "mimic":
            raise SystemExit("prepare is only needed for --source mimic")
        prepare_mimic(cfg)
        return

    results = _clean(run(cfg, args.source, args.llm))
    out_dir = Path(cfg["results_dir"]) / args.source
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    write_report(results, out_dir / "results.md")
    log_mlflow(results, out_dir)
    print((out_dir / "results.md").read_text())


if __name__ == "__main__":
    main()
