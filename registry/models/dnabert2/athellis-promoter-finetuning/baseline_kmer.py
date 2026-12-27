"""Evaluate a 4-mer logistic regression baseline on GUE promoter data."""

import json
import os
import time

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


DATA_DIR = "GUE/prom/prom_300_all"
OUTPUT_DIR = "evidence"
RANDOM_SEED = 42


def load_data(filename):
    data = pd.read_csv(os.path.join(DATA_DIR, filename))
    sequences = data["sequence"].astype(str).str.upper().tolist()
    labels = data["label"].astype(int).to_numpy()
    return sequences, labels


def calculate_metrics(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "precision_macro": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_sequences, train_labels = load_data("train.csv")
    dev_sequences, dev_labels = load_data("dev.csv")
    test_sequences, test_labels = load_data("test.csv")

    # Sparse 4-mer counts represent DNA without a pretrained neural model.
    vectorizer = CountVectorizer(
        analyzer="char",
        ngram_range=(4, 4),
        lowercase=False,
    )

    x_train = vectorizer.fit_transform(train_sequences)
    x_dev = vectorizer.transform(dev_sequences)
    x_test = vectorizer.transform(test_sequences)

    results = {
        "model": "4-mer count logistic regression",
        "random_seed": RANDOM_SEED,
        "dataset": "GUE/prom/prom_300_all",
        "feature_count": int(x_train.shape[1]),
        "experiments": [],
    }

    for fraction in [0.10, 0.25, 1.0]:
        if fraction == 1.0:
            indices = list(range(len(train_labels)))
        else:
            indices, _ = train_test_split(
                list(range(len(train_labels))),
                train_size=fraction,
                stratify=train_labels,
                random_state=RANDOM_SEED,
            )

        start = time.perf_counter()

        # Logistic regression provides a simple, interpretable CPU baseline.
        model = LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            random_state=RANDOM_SEED,
        )
        model.fit(x_train[indices], train_labels[indices])

        train_seconds = time.perf_counter() - start
        dev_predictions = model.predict(x_dev)

        record = {
            "train_fraction": fraction,
            "train_samples": len(indices),
            "training_seconds": round(train_seconds, 3),
            "validation": calculate_metrics(dev_labels, dev_predictions),
        }

        # Evaluate the held-out test set only for the full-data model.
        if fraction == 1.0:
            test_predictions = model.predict(x_test)
            record["test"] = calculate_metrics(
                test_labels, test_predictions
            )

        results["experiments"].append(record)
        print(json.dumps(record, indent=2), flush=True)

    output_path = os.path.join(OUTPUT_DIR, "baseline_results.json")
    with open(output_path, "w") as output:
        json.dump(results, output, indent=2)

    print(f"Saved results to {output_path}", flush=True)


if __name__ == "__main__":
    main()
