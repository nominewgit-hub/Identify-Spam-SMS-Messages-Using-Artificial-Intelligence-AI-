"""Measure the spam filter on messages it has never seen.

Usage: python train.py
"""

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import cross_validate, train_test_split

from spam_filter import build_model, load_messages

RESULTS_PATH = Path(__file__).parent / "results" / "metrics.json"


def main() -> None:
    messages, labels = load_messages()
    x_train, x_test, y_train, y_test = train_test_split(
        messages, labels, test_size=0.2, stratify=labels, random_state=42
    )

    # Cross-validation on the training part only; the test part stays untouched
    scores = cross_validate(
        build_model(), x_train, y_train, cv=5, scoring=("accuracy", "precision", "recall")
    )

    predicted = build_model().fit(x_train, y_train).predict(x_test)
    correct_ham, false_alarms, missed_spam, caught_spam = map(
        int, confusion_matrix(y_test, predicted).ravel()
    )

    metrics = {
        "messages": len(messages),
        "test_messages": len(x_test),
        "accuracy": round(accuracy_score(y_test, predicted), 3),
        "precision": round(precision_score(y_test, predicted), 3),
        "recall": round(recall_score(y_test, predicted), 3),
        "caught_spam": caught_spam,
        "missed_spam": missed_spam,
        "false_alarms": false_alarms,
        "correct_ham": correct_ham,
        "cross_validation": {
            name: round(float(scores[f"test_{name}"].mean()), 3)
            for name in ("accuracy", "precision", "recall")
        },
    }
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
