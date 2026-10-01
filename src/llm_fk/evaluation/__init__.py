"""Evaluate foreign-key predictions and Profiler pruning against ground truth."""
import csv
from pathlib import Path


def read_pairs(path, *, labeled=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = ["Table_A", "Column_A", "Table_B", "Column_B"]
        if not reader.fieldnames or not set(columns) <= set(reader.fieldnames):
            raise ValueError("Expected four-column foreign-key CSV")
        result = set()
        for row in reader:
            if labeled and "label" in row:
                label = row["label"].strip().lower()
                if label not in {"0", "1", "true", "false", "yes", "no"}:
                    raise ValueError("Labels must be binary")
                if label in {"0", "false", "no"}:
                    continue
            result.add(tuple(row[c] for c in columns))
        return result


def evaluate(predictions, truth, candidates=None):
    predicted, expected = set(predictions), set(truth)
    full_expected = expected.copy()
    if candidates is not None:
        candidates = set(candidates)
        if not predicted <= candidates:
            raise ValueError("Predictions contain pairs outside the supplied candidate set")
        expected &= candidates
    tp = len(predicted & expected)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(expected) if expected else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "true_positives": tp, "false_positives": len(predicted - expected),
            "false_negatives": len(expected - predicted),
            "evaluation_scope": "profiler_candidates" if candidates is not None else "all_ground_truth",
            "profiler_candidate_count": len(candidates) if candidates is not None else None,
            "pruned_true_foreign_keys": len(full_expected - candidates) if candidates is not None else None,
            "ground_truth_outside_candidates": len(full_expected - candidates) if candidates is not None else 0}
