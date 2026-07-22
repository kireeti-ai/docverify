"""
DocVeriFy — Evaluation Harness
================================
Measures field-extraction quality on BOTH the clean validation split and
the degraded/adversarial split, then reports a Robustness Gap: how much
accuracy is lost under real-world-like conditions, broken down per
degradation type and severity. This is the custom metric design piece
that mirrors HyperVerge's "design evaluation benchmarks beyond clean
validation datasets" requirement.

Metrics:
  - Exact Match (EM): field value predicted exactly right (case-insensitive,
    whitespace-normalized)
  - Character Error Rate (CER): Levenshtein distance / reference length,
    useful for partial-credit on OCR-style errors
  - Robustness Gap: EM_clean - EM_degraded, reported per (degradation, severity)

Usage (after you've run inference and saved predictions as JSONL):
    python evaluate.py --predictions ../outputs/predictions.jsonl \
                        --clean_ann ../data/clean/annotations.jsonl \
                        --degraded_ann ../data/degraded/annotations.jsonl

Predictions JSONL format expected (one line per image+field prediction):
    {"image": "idcard_0007.png", "field_name": "id_number", "prediction": "1234-5678-9012"}
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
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
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return levenshtein(normalize(pred), normalize(ref)) / max(len(normalize(ref)), 1)


def load_ground_truth(ann_path):
    """Returns dict: image_filename -> {field_name: value, ...}"""
    gt = {}
    for line in open(ann_path):
        rec = json.loads(line)
        gt[rec["image"]] = rec["fields"]
    return gt, [json.loads(l) for l in open(ann_path)]


def score_predictions(predictions, ground_truth):
    """
    predictions: list of {"image":..., "field_name":..., "prediction":...}
    ground_truth: dict image -> {field_name: value}
    Returns list of per-prediction score dicts.
    """
    scored = []
    for p in predictions:
        gt_fields = ground_truth.get(p["image"])
        if gt_fields is None or p["field_name"] not in gt_fields:
            continue
        ref = str(gt_fields[p["field_name"]])
        pred = str(p["prediction"])
        em = int(normalize(pred) == normalize(ref))
        c = cer(pred, ref)
        scored.append({**p, "reference": ref, "exact_match": em, "cer": c})
    return scored


def aggregate(scored, group_keys):
    """group_keys: list of extra keys present in the degraded annotations
    (e.g. 'degradation', 'severity') to break results down by."""
    buckets = defaultdict(lambda: {"n": 0, "em": 0, "cer_sum": 0.0})
    for s in scored:
        key = tuple(s.get(k, "clean") for k in group_keys) if group_keys else ("overall",)
        buckets[key]["n"] += 1
        buckets[key]["em"] += s["exact_match"]
        buckets[key]["cer_sum"] += s["cer"]

    rows = []
    for key, v in buckets.items():
        n = v["n"]
        rows.append({
            "group": key,
            "n": n,
            "exact_match_rate": v["em"] / n if n else 0.0,
            "avg_cer": v["cer_sum"] / n if n else 0.0,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="JSONL of model predictions")
    ap.add_argument("--clean_ann", default="../data/clean/annotations.jsonl")
    ap.add_argument("--degraded_ann", default="../data/degraded/annotations.jsonl")
    args = ap.parse_args()

    predictions = [json.loads(l) for l in open(args.predictions)]

    clean_gt, _ = load_ground_truth(args.clean_ann)
    degraded_gt_by_image = {}
    degraded_meta = {}
    for line in open(args.degraded_ann):
        rec = json.loads(line)
        degraded_gt_by_image[rec["image"]] = rec["fields"]
        degraded_meta[rec["image"]] = {"degradation": rec["degradation"], "severity": rec["severity"]}

    clean_preds = [p for p in predictions if p["image"] in clean_gt]
    degraded_preds = [p for p in predictions if p["image"] in degraded_gt_by_image]

    clean_scored = score_predictions(clean_preds, clean_gt)
    degraded_scored = score_predictions(degraded_preds, degraded_gt_by_image)
    for s in degraded_scored:
        s.update(degraded_meta[s["image"]])

    clean_overall = aggregate(clean_scored, [])
    degraded_by_type = aggregate(degraded_scored, ["degradation", "severity"])
    degraded_overall = aggregate(degraded_scored, [])

    print("=" * 60)
    print("CLEAN SPLIT")
    for r in clean_overall:
        print(f"  Exact Match: {r['exact_match_rate']:.3f}   Avg CER: {r['avg_cer']:.3f}   (n={r['n']})")

    print("\nDEGRADED SPLIT (overall)")
    for r in degraded_overall:
        print(f"  Exact Match: {r['exact_match_rate']:.3f}   Avg CER: {r['avg_cer']:.3f}   (n={r['n']})")

    if clean_overall and degraded_overall:
        gap = clean_overall[0]["exact_match_rate"] - degraded_overall[0]["exact_match_rate"]
        print(f"\nROBUSTNESS GAP (clean EM - degraded EM): {gap:.3f}")

    print("\nBREAKDOWN BY DEGRADATION TYPE x SEVERITY")
    print(f"  {'degradation':<16}{'severity':<10}{'EM':>8}{'CER':>8}{'n':>6}")
    for r in sorted(degraded_by_type, key=lambda x: (x["group"][0], x["group"][1])):
        deg, sev = r["group"]
        print(f"  {deg:<16}{sev:<10}{r['exact_match_rate']:>8.3f}{r['avg_cer']:>8.3f}{r['n']:>6}")

    out = {
        "clean": clean_overall,
        "degraded_overall": degraded_overall,
        "degraded_by_type": [{"degradation": g[0], "severity": g[1], **{k: v for k, v in r.items() if k != "group"}} for r in degraded_by_type for g in [r["group"]]],
    }
    Path("../outputs/eval_report.json").parent.mkdir(parents=True, exist_ok=True)
    with open("../outputs/eval_report.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved detailed report to ../outputs/eval_report.json")


if __name__ == "__main__":
    main()
