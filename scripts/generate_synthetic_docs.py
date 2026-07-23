"""
DocVeriFy — Synthetic Document Generator (CLI entry point)
===========================================================
Generates synthetic ID-card and invoice images with ground-truth annotations.
All generation logic lives in docverify.doc_generators.

Output:
    data/clean/images/*.png
    data/clean/annotations.jsonl

Usage:
    python generate_synthetic_docs.py
    python generate_synthetic_docs.py --id_cards 250 --invoices 250
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Allow ``import docverify`` when running directly from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docverify.doc_generators import make_id_card, make_invoice

ROOT    = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "clean"
IMG_DIR = OUT_DIR / "images"


def generate(n_id_cards: int = 250, n_invoices: int = 250) -> None:
    """Generates and saves all synthetic documents + annotation file."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    records = (
        [make_id_card(i, IMG_DIR) for i in range(n_id_cards)]
        + [make_invoice(i, IMG_DIR) for i in range(n_invoices)]
    )
    random.shuffle(records)

    ann_path = OUT_DIR / "annotations.jsonl"
    with open(ann_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"Generated {len(records)} documents → {IMG_DIR}")
    print(f"Annotations → {ann_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="DocVeriFy synthetic data generator")
    ap.add_argument("--id_cards", type=int, default=250,
                    help="Number of ID card images to generate")
    ap.add_argument("--invoices", type=int, default=250,
                    help="Number of invoice images to generate")
    args = ap.parse_args()
    generate(args.id_cards, args.invoices)


if __name__ == "__main__":
    main()
