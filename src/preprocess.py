"""Text cleaning used by the status classifier.

This matches the notebook: lowercase, strip punctuation, tokenize,
drop English stop words, and lemmatize. VADER is intentionally not
run on this cleaned text, because it needs the original wording.
"""

from __future__ import annotations

import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_READY = False
_LEMMATIZER: WordNetLemmatizer | None = None
_STOPWORDS: set[str] | None = None


def ensure_nltk() -> None:
    """Download the small NLTK pieces this project needs, once."""
    global _READY, _LEMMATIZER, _STOPWORDS
    if _READY:
        return
    for resource, path in (
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("vader_lexicon", "sentiment/vader_lexicon.zip"),
    ):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)
    _LEMMATIZER = WordNetLemmatizer()
    _STOPWORDS = set(stopwords.words("english"))
    _READY = True


def preprocess_text(text: str) -> str:
    """Return the cleaned string the linear SVM was trained on."""
    if not isinstance(text, str):
        return ""
    ensure_nltk()
    assert _LEMMATIZER is not None and _STOPWORDS is not None
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    cleaned = [
        _LEMMATIZER.lemmatize(word) for word in tokens if word not in _STOPWORDS
    ]
    return " ".join(cleaned)
