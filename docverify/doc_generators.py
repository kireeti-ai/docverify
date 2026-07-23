"""
docverify.doc_generators
========================
Synthetic document image generators for ID cards and invoices.
All data is randomly generated — no real PII, no copyrighted templates.

Output format per document
--------------------------
{
    "image":    "idcard_0001.png",
    "doc_type": "id_card" | "invoice",
    "fields":   {field_name: ground_truth_value, ...}
}
"""

from __future__ import annotations

import random
import string
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from faker import Faker

# ---------------------------------------------------------------------------
# Seeded RNG so generation is reproducible
# ---------------------------------------------------------------------------

fake = Faker()
random.seed(42)
Faker.seed(42)

# ---------------------------------------------------------------------------
# Canvas size
# ---------------------------------------------------------------------------

CANVAS_W: int = 900
CANVAS_H: int = 560

# ---------------------------------------------------------------------------
# Color palettes: (accent_rgb, background_rgb)
# ---------------------------------------------------------------------------

PALETTE: list[tuple[tuple, tuple]] = [
    ((25, 55, 109),  (240, 244, 250)),
    ((80, 30, 30),   (250, 244, 240)),
    ((20, 90, 60),   (240, 250, 244)),
    ((60, 30, 90),   (247, 240, 250)),
]

# ---------------------------------------------------------------------------
# Font helpers
# ---------------------------------------------------------------------------

_FONT_CANDIDATES: list[str] = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def get_font(size: int) -> ImageFont.FreeTypeFont:
    """Loads the first available DejaVu font at *size*, falling back to default."""
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_L = get_font(28)
FONT_M = get_font(22)
FONT_S = get_font(18)


# ---------------------------------------------------------------------------
# Random field helpers
# ---------------------------------------------------------------------------


def random_id_number() -> str:
    """Returns a random ID string in ``XXXX-XXXX-XXXX`` format."""
    groups = [
        "".join(random.choices(string.digits, k=4)) for _ in range(3)
    ]
    return "-".join(groups)


def _random_date(start: datetime, end: datetime) -> str:
    delta = end - start
    d = start + timedelta(days=random.randint(0, delta.days))
    return d.strftime("%d-%m-%Y")


def random_dob() -> str:
    """Returns a random date of birth between 1960 and 2005."""
    return _random_date(datetime(1960, 1, 1), datetime(2005, 12, 31))


def random_expiry() -> str:
    """Returns a random expiry date between 2025 and 2032."""
    return _random_date(datetime(2025, 1, 1), datetime(2032, 12, 31))


# ---------------------------------------------------------------------------
# Document generators
# ---------------------------------------------------------------------------


def make_id_card(idx: int, out_dir: Path) -> dict:
    """
    Renders one synthetic ID card image and returns its annotation record.

    Parameters
    ----------
    idx:     Sequential index used in the output filename.
    out_dir: Directory where the PNG will be saved.
    """
    accent, bg = random.choice(PALETTE)
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), bg)
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, CANVAS_W, 90], fill=accent)
    org_name = random.choice(
        ["NATIONAL IDENTITY AUTHORITY", "UNIFIED CIVIL REGISTRY", "STATE ID SERVICES"]
    )
    draw.text((30, 25), org_name, font=FONT_L, fill=(255, 255, 255))
    draw.text((30, 60), "IDENTITY CARD", font=FONT_S, fill=(220, 220, 220))

    # Photo placeholder
    draw.rectangle([40, 120, 220, 340], outline=accent, width=3)
    draw.text((70, 210), "PHOTO", font=FONT_M, fill=accent)

    # Field values
    name       = fake.name()
    dob        = random_dob()
    id_number  = random_id_number()
    address    = fake.address().replace("\n", ", ")
    expiry     = random_expiry()
    gender     = random.choice(["MALE", "FEMALE"])

    fields = {
        "full_name":     name,
        "date_of_birth": dob,
        "id_number":     id_number,
        "gender":        gender,
        "address":       address,
        "expiry_date":   expiry,
    }

    y = 130
    for label, value in [
        ("Full Name", name), ("Date of Birth", dob), ("ID Number", id_number),
        ("Gender", gender), ("Address", address), ("Expiry Date", expiry),
    ]:
        draw.text((250, y), f"{label}:", font=FONT_S, fill=accent)
        if len(value) > 42:
            value = value[:42] + "..."
        draw.text((250, y + 24), value, font=FONT_M, fill=(20, 20, 20))
        y += 65

    # Footer bar
    draw.rectangle([0, CANVAS_H - 30, CANVAS_W, CANVAS_H], fill=accent)

    fname = f"idcard_{idx:04d}.png"
    img.save(out_dir / fname)
    return {"image": fname, "doc_type": "id_card", "fields": fields}


def make_invoice(idx: int, out_dir: Path) -> dict:
    """
    Renders one synthetic invoice image and returns its annotation record.

    Parameters
    ----------
    idx:     Sequential index used in the output filename.
    out_dir: Directory where the PNG will be saved.
    """
    accent, _ = random.choice(PALETTE)
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, CANVAS_W, 80], fill=accent)
    draw.text((30, 22), "INVOICE", font=FONT_L, fill=(255, 255, 255))

    invoice_no   = "INV-" + "".join(random.choices(string.digits, k=6))
    invoice_date = random_dob()   # reuse date generator for variety
    bill_to      = fake.name()
    company      = fake.company()
    amount       = f"${random.randint(120, 9800)}.{random.randint(0, 99):02d}"
    tax_id       = "".join(random.choices(string.digits, k=9))

    fields = {
        "invoice_number": invoice_no,
        "invoice_date":   invoice_date,
        "bill_to":        bill_to,
        "vendor":         company,
        "total_amount":   amount,
        "tax_id":         tax_id,
    }

    y = 110
    for label, value in [
        ("Invoice No.", invoice_no), ("Invoice Date", invoice_date),
        ("Bill To", bill_to), ("Vendor", company),
        ("Tax ID", tax_id), ("Total Amount", amount),
    ]:
        draw.text((40, y), f"{label}:", font=FONT_S, fill=(100, 100, 100))
        draw.text((260, y), value, font=FONT_M, fill=(20, 20, 20))
        y += 55

    draw.line([(40, y + 10), (CANVAS_W - 40, y + 10)], fill=accent, width=2)
    draw.text((40, y + 30), "Thank you for your business.", font=FONT_S, fill=(120, 120, 120))

    fname = f"invoice_{idx:04d}.png"
    img.save(out_dir / fname)
    return {"image": fname, "doc_type": "invoice", "fields": fields}
