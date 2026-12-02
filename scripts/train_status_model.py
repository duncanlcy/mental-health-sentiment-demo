"""Train the same linear SVM used in the notebook and save it for the demo.

The CSV is not part of this repo. Download Combined Data.csv from
https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health
and pass its path:

    python scripts/train_status_model.py --csv "Combined Data.csv"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import preprocess_text  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "models" / "status_svm.joblib",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    clean = df.dropna(subset=["statement"]).copy()
    print(f"Rows after dropping empty statements: {len(clean)}")

    processed = []
    total = len(clean)
    for i, text in enumerate(clean["statement"], start=1):
        processed.append(preprocess_text(text))
        if i % 5000 == 0 or i == total:
            print(f"Preprocessed {i}/{total}")
    clean["processed_statement"] = processed

    x_train, x_test, y_train, y_test = train_test_split(
        clean["processed_statement"],
        clean["status"],
        test_size=0.2,
        random_state=42,
        stratify=clean["status"],
    )
    print(f"Training set size: {len(x_train)}")
    print(f"Testing set size: {len(x_test)}")

    vectorizer = TfidfVectorizer(max_features=25000, ngram_range=(1, 2))
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    model = LinearSVC(C=1.0, random_state=42, max_iter=2000)
    model.fit(x_train_tfidf, y_train)
    predictions = model.predict(x_test_tfidf)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Overall Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": model}, args.out)
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
