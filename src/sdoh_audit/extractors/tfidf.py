"""Supervised baseline: TF-IDF n-grams with one logistic regression per label.

On synthetic data it trains on the unannotated pool (whose labels are known). On
MIMIC, where only the annotated notes have labels, it is scored with stratified
cross-validation over those notes, so no note is ever predicted by a model that
saw it in training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from ..labels import LABELS


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)


def _model() -> LogisticRegression:
    return LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)


class TfidfExtractor:
    name = "tfidf"

    def __init__(self, seed: int = 7):
        self.seed = seed
        self.vec: TfidfVectorizer | None = None
        self.models: dict[str, LogisticRegression | int] = {}

    def fit(self, train: pd.DataFrame) -> TfidfExtractor:
        self.vec = _vectorizer()
        X = self.vec.fit_transform(train["text"])
        for label in LABELS:
            y = train[label].to_numpy()
            if y.min() == y.max():  # a label with one class: predict that constant
                self.models[label] = int(y[0])
            else:
                self.models[label] = _model().fit(X, y)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.vec is not None, "call fit() first"
        X = self.vec.transform(df["text"])
        out = {"note_id": df["note_id"].tolist()}
        for label in LABELS:
            m = self.models[label]
            out[label] = np.full(X.shape[0], m) if isinstance(m, int) else m.predict(X)
        return pd.DataFrame(out)

    def cross_val_predict(self, gold: pd.DataFrame, folds: int = 5) -> pd.DataFrame:
        """Out-of-fold predictions for every annotated note."""
        preds = []
        stratify = gold[LABELS].sum(axis=1).clip(upper=2)  # 0, 1, 2+ positive labels
        n_splits = min(folds, int(stratify.value_counts().min()) or 2)
        skf = StratifiedKFold(n_splits=max(n_splits, 2), shuffle=True, random_state=self.seed)
        for train_idx, test_idx in skf.split(gold, stratify):
            model = TfidfExtractor(self.seed).fit(gold.iloc[train_idx])
            preds.append(model.predict(gold.iloc[test_idx]))
        return pd.concat(preds).set_index("note_id").loc[gold["note_id"]].reset_index()
