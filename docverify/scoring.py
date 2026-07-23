"""
docverify.scoring
=================
Evaluation metrics for field-extraction quality.

Metrics
-------
- Exact Match (EM): field value predicted exactly right
  (case-insensitive, whitespace-normalised).
- Character Error Rate (CER): Levenshtein distance / reference length,
  giving partial credit on OCR-style near-misses.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# String normalisation
# ---------------------------------------------------------------------------


def normalize(s: str) -> str:
    """Lowercase and collapse whitespace."""
    return re.sub(r"\s+", " ", s.strip().lower())


# ---------------------------------------------------------------------------
# Levenshtein distance (pure-Python, no external deps)
# ---------------------------------------------------------------------------


def levenshtein(a: str, b: str) -> int:
    """Returns the edit distance between strings *a* and *b*."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def cer(pred: str, ref: str) -> float:
    """
    Character Error Rate: ``levenshtein(pred, ref) / len(ref)``.
    Returns 0.0 when both strings are empty; 1.0 when ref is empty but pred is not.
    """
    if not ref:
        return 0.0 if not pred else 1.0
    return levenshtein(normalize(pred), normalize(ref)) / max(len(normalize(ref)), 1)


# ---------------------------------------------------------------------------
# Ground-truth loading
# ---------------------------------------------------------------------------


def load_ground_truth(ann_path: Path) -> tuple[dict, list[dict]]:
    """
    Parses a JSONL annotation file.

    Returns
    -------
    gt_by_image : dict mapping image filename → {field_name: value}
    records     : raw list of all annotation dicts
    """
    records = [json.loads(line) for line in open(ann_path)]
    gt_by_image = {rec["image"]: rec["fields"] for rec in records}
    return gt_by_image, records


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_predictions(
    predictions: list[dict],
    ground_truth: dict,
) -> list[dict]:
    """
    Scores each prediction against ground truth.

    Parameters
    ----------
    predictions:  list of ``{image, field_name, prediction}`` dicts
    ground_truth: dict mapping image → {field_name: value}

    Returns
    -------
    List of per-prediction score dicts that add ``reference``,
    ``exact_match`` (0 or 1), and ``cer`` (float) to the input.
    """
    scored: list[dict] = []
    for p in predictions:
        gt_fields = ground_truth.get(p["image"])
        if gt_fields is None or p["field_name"] not in gt_fields:
            continue
        ref  = str(gt_fields[p["field_name"]])
        pred = str(p["prediction"])
        scored.append(
            {
                **p,
                "reference":    ref,
                "exact_match":  int(normalize(pred) == normalize(ref)),
                "cer":          cer(pred, ref),
            }
        )
    return scored


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate(scored: list[dict], group_keys: list[str]) -> list[dict]:
    """
    Aggregates scored predictions into bucketed summary rows.

    Parameters
    ----------
    scored:     output of :func:`score_predictions`
    group_keys: annotation keys to group by (e.g. ``["degradation", "severity"]``);
                pass an empty list for an overall aggregate.

    Returns
    -------
    List of dicts with ``group``, ``n``, ``exact_match_rate``, ``avg_cer``.
    """
    buckets: dict = defaultdict(lambda: {"n": 0, "em": 0, "cer_sum": 0.0})

    for s in scored:
        key = tuple(s.get(k, "clean") for k in group_keys) if group_keys else ("overall",)
        buckets[key]["n"]       += 1
        buckets[key]["em"]      += s["exact_match"]
        buckets[key]["cer_sum"] += s["cer"]

    rows: list[dict] = []
    for key, v in buckets.items():
        n = v["n"]
        rows.append(
            {
                "group":            key,
                "n":                n,
                "exact_match_rate": v["em"] / n if n else 0.0,
                "avg_cer":          v["cer_sum"] / n if n else 0.0,
            }
        )
    return rows
