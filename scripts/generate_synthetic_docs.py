"""
DocVeriFy — Synthetic Document Generator
==========================================
Generates synthetic ID-card and invoice document images with ground-truth
field annotations, mimicking the kind of "identity verification / document
intelligence" data HyperVerge works with (without using any real PII or
copyrighted templates — everything is generated from scratch).

Output:
  data/clean/images/*.png
  data/clean/annotations.jsonl   (one JSON object per line: {image, doc_type, fields})

Each record's "fields" is a dict of field_name -> ground_truth_value, which
is what the VLM will be trained/evaluated to extract.
"""
import json
import random
import string
from pathlib import Path
from datetime import datetime, timedelta

from PIL import Image, ImageDraw, ImageFont
from faker import Faker

fake = Faker()
random.seed(42)
Faker.seed(42)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "clean"
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

W, H = 900, 560


def get_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


FONT_L = get_font(28)
FONT_M = get_font(22)
FONT_S = get_font(18)


def random_id_number():
    return "".join(random.choices(string.digits, k=4)) + "-" + "".join(random.choices(string.digits, k=4)) + "-" + "".join(random.choices(string.digits, k=4))


def random_dob():
    start = datetime(1960, 1, 1)
    end = datetime(2005, 12, 31)
    d = start + timedelta(days=random.randint(0, (end - start).days))
    return d.strftime("%d-%m-%Y")


def random_expiry():
    start = datetime(2025, 1, 1)
    end = datetime(2032, 12, 31)
    d = start + timedelta(days=random.randint(0, (end - start).days))
    return d.strftime("%d-%m-%Y")


PALETTE = [
    ((25, 55, 109), (240, 244, 250)),
    ((80, 30, 30), (250, 244, 240)),
    ((20, 90, 60), (240, 250, 244)),
    ((60, 30, 90), (247, 240, 250)),
]


def make_id_card(idx: int):
    accent, bg = random.choice(PALETTE)
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, 90], fill=accent)
    org_name = random.choice(["NATIONAL IDENTITY AUTHORITY", "UNIFIED CIVIL REGISTRY", "STATE ID SERVICES"])
    draw.text((30, 25), org_name, font=FONT_L, fill=(255, 255, 255))
    draw.text((30, 60), "IDENTITY CARD", font=FONT_S, fill=(220, 220, 220))

    # photo placeholder box
    draw.rectangle([40, 120, 220, 340], outline=accent, width=3)
    draw.text((70, 210), "PHOTO", font=FONT_M, fill=accent)

    name = fake.name()
    dob = random_dob()
    id_number = random_id_number()
    address = fake.address().replace("\n", ", ")
    expiry = random_expiry()
    gender = random.choice(["MALE", "FEMALE"])

    fields = {
        "full_name": name,
        "date_of_birth": dob,
        "id_number": id_number,
        "gender": gender,
        "address": address,
        "expiry_date": expiry,
    }

    y = 130
    rows = [
        ("Full Name", name),
        ("Date of Birth", dob),
        ("ID Number", id_number),
        ("Gender", gender),
        ("Address", address),
        ("Expiry Date", expiry),
    ]
    for label, value in rows:
        draw.text((250, y), f"{label}:", font=FONT_S, fill=accent)
        # wrap long values (address)
        max_chars = 42
        if len(value) > max_chars:
            value = value[:max_chars] + "..."
        draw.text((250, y + 24), value, font=FONT_M, fill=(20, 20, 20))
        y += 65

    draw.rectangle([0, H - 30, W, H], fill=accent)

    fname = f"idcard_{idx:04d}.png"
    img.save(IMG_DIR / fname)
    return {"image": fname, "doc_type": "id_card", "fields": fields}


def make_invoice(idx: int):
    accent, bg = random.choice(PALETTE)
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, 80], fill=accent)
    draw.text((30, 22), "INVOICE", font=FONT_L, fill=(255, 255, 255))

    invoice_no = "INV-" + "".join(random.choices(string.digits, k=6))
    invoice_date = random_dob()  # reuse date generator
    bill_to = fake.name()
    company = fake.company()
    amount = f"${random.randint(120, 9800)}.{random.randint(0,99):02d}"
    tax_id = "".join(random.choices(string.digits, k=9))

    fields = {
        "invoice_number": invoice_no,
        "invoice_date": invoice_date,
        "bill_to": bill_to,
        "vendor": company,
        "total_amount": amount,
        "tax_id": tax_id,
    }

    y = 110
    rows = [
        ("Invoice No.", invoice_no),
        ("Invoice Date", invoice_date),
        ("Bill To", bill_to),
        ("Vendor", company),
        ("Tax ID", tax_id),
        ("Total Amount", amount),
    ]
    for label, value in rows:
        draw.text((40, y), f"{label}:", font=FONT_S, fill=(100, 100, 100))
        draw.text((260, y), value, font=FONT_M, fill=(20, 20, 20))
        y += 55

    draw.line([(40, y + 10), (W - 40, y + 10)], fill=accent, width=2)
    draw.text((40, y + 30), "Thank you for your business.", font=FONT_S, fill=(120, 120, 120))

    fname = f"invoice_{idx:04d}.png"
    img.save(IMG_DIR / fname)
    return {"image": fname, "doc_type": "invoice", "fields": fields}


def main(n_id_cards=250, n_invoices=250):
    records = []
    for i in range(n_id_cards):
        records.append(make_id_card(i))
    for i in range(n_invoices):
        records.append(make_invoice(i))
    random.shuffle(records)

    ann_path = OUT_DIR / "annotations.jsonl"
    with open(ann_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"Generated {len(records)} documents -> {IMG_DIR}")
    print(f"Annotations -> {ann_path}")


if __name__ == "__main__":
    main()
