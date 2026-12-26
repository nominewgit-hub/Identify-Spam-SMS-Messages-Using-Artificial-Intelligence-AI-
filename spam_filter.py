"""Text cleaning, data loading and the model, shared by train.py and app.py.

Training and prediction must clean text in exactly the same way. Keeping that
code in one place guarantees it.
"""

import re
from pathlib import Path

import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline

DATA_PATH = Path(__file__).parent / "data" / "spam.csv"

_stemmer = PorterStemmer()

# Links, phone numbers and money are strong hints of spam, but every message
# writes them differently. Replacing them with one shared word keeps the hint.
_REPLACEMENTS = [
    (re.compile(r"(https?://|www\.)\S+"), " urltoken "),
    (re.compile(r"\d{5,}"), " longnumbertoken "),
    (re.compile(r"[£$€]"), " moneytoken "),
    (re.compile(r"\d+"), " numbertoken "),
]


def clean_text(text: str) -> str:
    """Lower-case the text, replace links and numbers, then stem each word."""
    text = text.lower()
    for pattern, replacement in _REPLACEMENTS:
        text = pattern.sub(replacement, text)
    return " ".join(_stemmer.stem(word) for word in re.findall(r"[a-z]+", text))


def load_messages(path: Path = DATA_PATH) -> tuple[pd.Series, pd.Series]:
    """Return unique messages and their labels (1 = spam, 0 = not spam)."""
    raw = pd.read_csv(path, encoding="latin1")
    # Some messages contain commas and were split over the last three columns
    text = raw.drop(columns="v1").fillna("").agg(" ".join, axis=1).str.strip()
    data = pd.DataFrame({"text": text, "spam": (raw["v1"] == "spam").astype(int)})
    data = data.drop_duplicates("text")
    return data["text"], data["spam"]


def build_model() -> Pipeline:
    """TF-IDF features followed by Naive Bayes."""
    return make_pipeline(
        TfidfVectorizer(preprocessor=clean_text, max_features=3000),
        MultinomialNB(alpha=0.1),
    )
