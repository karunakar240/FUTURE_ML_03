from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .text_utils import clean_text


@dataclass
class CategoryPrediction:
    category: str
    probability: float


class JobCategoryClassifier:
    def __init__(self):
        self.model: Pipeline | None = None
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame, text_col: str, label_col: str) -> None:
        X = df[text_col].fillna("").astype(str).map(clean_text)
        y = df[label_col].fillna("").astype(str)

        self.model = Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, stop_words="english")),
                ("clf", LogisticRegression(max_iter=2000)),
            ]
        )
        self.model.fit(X, y)
        self.is_fitted = True

    def predict_top_k(self, jd_text: str, k: int = 3) -> List[CategoryPrediction]:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Classifier not fitted.")

        jd = clean_text(jd_text)
        proba = self.model.predict_proba([jd])[0]
        classes = list(self.model.classes_)

        pairs: List[Tuple[str, float]] = list(zip(classes, proba))
        pairs.sort(key=lambda x: x[1], reverse=True)

        top = pairs[: max(1, k)]
        return [CategoryPrediction(category=c, probability=float(p)) for c, p in top]