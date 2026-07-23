"""
DocVeriFy — Evaluation Harness (CLI entry point)
=================================================
Measures field-extraction quality on both the clean validation split and
the degraded/adversarial split, then reports a Robustness Gap metric.

All scoring logic lives in docverify.scoring.

Usage:
    python evaluate.py --predictions ../outputs/predictions.jsonl \
                       --clean_ann   ../data/clean/annotations.jsonl \
                       --degraded_ann ../data/degraded/annotations.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow ``import docverify`` when running directly from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docverify.scoring import (
    load_ground_truth,
    score_predictions,
    aggregate,
)


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------


def build_report(
    predictions: list[dict],
    clean_ann: str,
    degraded_ann: str,
) -> dict:
    """Scores predictions and aggregates results for both splits."""
    clean_gt, _      = load_ground_truth(clean_ann)
    degraded_gt, deg_records = load_ground_truth(degraded_ann)

    # Build per-image degradation metadata for joining
    deg_meta = {
        rec["image"]: {"degradation": rec["degradation"], "severity": rec["severity"]}
        for rec in deg_records
    }

    clean_preds    = [p for p in predictions if p["image"] in clean_gt]
    degraded_preds = [p for p in predictions if p["image"] in degraded_gt]

    clean_scored    = score_predictions(clean_preds, clean_gt)
    degraded_scored = score_predictions(degraded_preds, degraded_gt)
    for s in degraded_scored:
        s.update(deg_meta[s["image"]])

    return {
        "clean_overall":    aggregate(clean_scored, []),
        "degraded_overall": aggregate(degraded_scored, []),
        "degraded_by_type": aggregate(degraded_scored, ["degradation", "severity"]),
    }


def print_report(report: dict) -> None:
    """Pretty-prints the evaluation report to stdout."""
    clean    = report["clean_overall"]
    deg_all  = report["degraded_overall"]
    deg_type = report["degraded_by_type"]

    print("=" * 60)
    print("CLEAN SPLIT")
    for r in clean:
        print(f"  Exact Match: {r['exact_match_rate']:.3f}   "
              f"Avg CER: {r['avg_cer']:.3f}   (n={r['n']})")

    print("\nDEGRADED SPLIT (overall)")
    for r in deg_all:
        print(f"  Exact Match: {r['exact_match_rate']:.3f}   "
              f"Avg CER: {r['avg_cer']:.3f}   (n={r['n']})")

    if clean and deg_all:
        gap = clean[0]["exact_match_rate"] - deg_all[0]["exact_match_rate"]
        print(f"\nROBUSTNESS GAP (clean EM - degraded EM): {gap:.3f}")

    print("\nBREAKDOWN BY DEGRADATION TYPE x SEVERITY")
    print(f"  {'degradation':<16}{'severity':<10}{'EM':>8}{'CER':>8}{'n':>6}")
    for r in sorted(deg_type, key=lambda x: (x["group"][0], x["group"][1])):
        deg, sev = r["group"]
        print(f"  {deg:<16}{sev:<10}{r['exact_match_rate']:>8.3f}"
              f"{r['avg_cer']:>8.3f}{r['n']:>6}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="DocVeriFy evaluation harness")
    ap.add_argument("--predictions",  required=True,
                    help="JSONL of model predictions from infer.py")
    ap.add_argument("--clean_ann",    default="../data/clean/annotations.jsonl")
    ap.add_argument("--degraded_ann", default="../data/degraded/annotations.jsonl")
    args = ap.parse_args()

    predictions = [json.loads(l) for l in open(args.predictions)]
    report      = build_report(predictions, args.clean_ann, args.degraded_ann)
    print_report(report)

    # Serialise for downstream use
    out_path = Path("../outputs/eval_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Flatten group tuples to strings for JSON serialisation
    serialisable = {
        "clean":            report["clean_overall"],
        "degraded_overall": report["degraded_overall"],
        "degraded_by_type": [
            {"degradation": g[0], "severity": g[1],
             **{k: v for k, v in r.items() if k != "group"}}
            for r in report["degraded_by_type"]
            for g in [r["group"]]
        ],
    }
    with open(out_path, "w") as f:
        json.dump(serialisable, f, indent=2)
    print(f"\nSaved detailed report → {out_path}")


if __name__ == "__main__":
    main()
