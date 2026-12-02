"""Score one statement with VADER and the trained status SVM."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer

from src.preprocess import ensure_nltk, preprocess_text

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "status_svm.joblib"


def vader_label(compound: float) -> str:
    """Use the thresholds recommended by VADER's authors."""
    if compound >= 0.05:
        return "Positive"
    if compound <= -0.05:
        return "Negative"
    return "Neutral"


@lru_cache(maxsize=1)
def _tools() -> tuple[SentimentIntensityAnalyzer, object, object]:
    ensure_nltk()
    bundle = joblib.load(MODEL_PATH)
    return SentimentIntensityAnalyzer(), bundle["vectorizer"], bundle["model"]


def analyze(text: str) -> dict:
    """Return tone scores and the closest of the seven training labels."""
    statement = (text or "").strip()
    if not statement:
        raise ValueError("Enter a statement first.")

    sia, vectorizer, model = _tools()
    scores = sia.polarity_scores(statement)
    compound = float(scores["compound"])

    cleaned = preprocess_text(statement)
    features = vectorizer.transform([cleaned])
    label = str(model.predict(features)[0])
    raw = model.decision_function(features)[0]
    classes = [str(name) for name in model.classes_]
    order = np.argsort(raw)[::-1]
    ranked = [
        {"label": classes[int(i)], "score": round(float(raw[int(i)]), 3)}
        for i in order
    ]
    return {
        "statement": statement,
        "sentiment": vader_label(compound),
        "compound": round(compound, 4),
        "positive": round(float(scores["pos"]), 4),
        "neutral": round(float(scores["neu"]), 4),
        "negative": round(float(scores["neg"]), 4),
        "status": label,
        "ranking": ranked,
        "cleaned": cleaned,
    }
