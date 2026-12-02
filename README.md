# Mental health sentiment demo

A small local demo of a sentiment-analysis project on public posts about mental health. The full write-up, charts, and model comparison are in [`notebook/SentimentAnalysis.ipynb`](notebook/SentimentAnalysis.ipynb).

The dataset is [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) (Suchintika Sarkar, Kaggle): 53,043 statements labelled Normal, Depression, Suicidal, Anxiety, Bipolar, Stress, or Personality disorder. The CSV is not in this repo.

## Run the demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit opens a local page. Type a statement and press Analyze. The page shows two different readings:

- **VADER** scores the original wording as Positive, Neutral, or Negative. It needs no training. Compound scores of at least 0.05 are Positive, and scores of −0.05 or below are Negative.
- **Linear SVM** predicts which of the seven dataset labels the cleaned text is closest to. Cleaning lowercases the text, removes punctuation and English stop words, and lemmatizes the remaining words. Those words become TF-IDF features (up to 25,000 unigrams and bigrams).

This is a class project, not a diagnosis. The labels were not made by a clinician. If you are in crisis, call or text 988.

## What the notebook found

On a stratified 20% test split (10,537 statements):

| Task | Result |
| --- | --- |
| Seven-way status, linear SVM | **75.2%** accuracy |
| Guessing the largest class (Normal) | about 31% |
| Distressed vs Normal, linear SVM | **93.2%** accuracy, F1 0.95 |
| Distressed vs Normal, VADER | 70.1% accuracy, F1 0.76 |

VADER called 54.9% of statements Negative, 32.7% Positive, and 12.4% Neutral. It often misses distress when a post uses words like "help", "hope", or "love". The SVM is stronger because it learned those patterns, though Depression and Suicidal still get confused with each other, and part of the accuracy comes from differences in post length and source.

Per-class F1 on the seven-way test: Normal 0.90, Bipolar 0.80, Anxiety 0.78, Depression 0.69, Personality disorder 0.67, Suicidal 0.63, Stress 0.56.

## Train the model again

The file `models/status_svm.joblib` is the demo model. Rebuilding it with the command below reproduced the notebook result: **75.15%** accuracy on the same test split. Download `Combined Data.csv` from the Kaggle page above and run:

```bash
python scripts/train_status_model.py --csv "Combined Data.csv"
```

The script uses the same split as the notebook: `test_size=0.2`, `random_state=42`, stratified by label, then `TfidfVectorizer(max_features=25000, ngram_range=(1, 2))` and `LinearSVC(C=1.0, random_state=42)`.
