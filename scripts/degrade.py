"""
DocVeriFy — Degradation Pipeline (CLI entry point)
====================================================
Applies real-world scan/capture degradations to the clean synthetic documents.
All degradation logic lives in docverify.degradations.

Usage:
    python degrade.py           # degrade all clean images
    python degrade.py 10        # degrade only the first 10 (for quick testing)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

# Allow ``import docverify`` when running directly from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docverify.degradations import degrade_record, DEGRADATIONS, SEVERITIES

random.seed(7)
np.random.seed(7)

ROOT      = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
DEG_DIR   = ROOT / "data" / "degraded"


def run(limit: int | None = None) -> None:
    """Degrades all (or *limit*) clean images and writes annotations."""
    out_img_dir = DEG_DIR / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in open(CLEAN_DIR / "annotations.jsonl")]
    if limit:
        records = records[:limit]

    out_records: list[dict] = []
    for rec in records:
        out_records.extend(
            degrade_record(rec, CLEAN_DIR / "images", out_img_dir)
        )

    ann_path = DEG_DIR / "annotations.jsonl"
    with open(ann_path, "w") as f:
        for r in out_records:
            f.write(json.dumps(r) + "\n")

    print(
        f"Generated {len(out_records)} degraded images — "
        f"{len(DEGRADATIONS)} types × {len(SEVERITIES)} severities"
    )
    print(f"→ {ann_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="DocVeriFy degradation pipeline")
    ap.add_argument("limit", nargs="?", type=int, default=None,
                    help="Process only the first N clean images (omit for all)")
    args = ap.parse_args()
    run(args.limit)


if __name__ == "__main__":
    main()
