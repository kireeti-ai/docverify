"""
DocVeriFy — Degradation Pipeline
=================================
Applies real-world scan/capture degradations to the clean synthetic documents,
producing an "adversarial" test split. This is the counterpart to
HyperVerge's ask: "design evaluation benchmarks beyond clean validation
datasets" / "build evaluation harnesses against noisy, adversarial, and
real-world inputs."

Degradation types:
  - gaussian_blur   : simulates out-of-focus phone camera capture
  - rotation        : simulates skewed/crooked scans (+/- up to 15 deg)
  - jpeg_compress   : simulates heavy compression artifacts (low quality)
  - gaussian_noise  : simulates low-light sensor noise
  - glare           : simulates a specular highlight from lamination/light
  - low_contrast    : simulates faded/worn documents or poor scanner exposure

Each clean image is degraded at multiple severities so we can plot an
accuracy-vs-severity curve, not just a single robustness number.
"""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import io

random.seed(7)
np.random.seed(7)

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
DEG_DIR = ROOT / "data" / "degraded"
DEG_IMG_DIR = DEG_DIR / "images"
DEG_IMG_DIR.mkdir(parents=True, exist_ok=True)

SEVERITIES = ["mild", "moderate", "severe"]

BLUR_RADIUS = {"mild": 1.2, "moderate": 2.5, "severe": 4.5}
ROTATE_DEG = {"mild": 3, "moderate": 8, "severe": 15}
JPEG_QUALITY = {"mild": 45, "moderate": 25, "severe": 12}
NOISE_SIGMA = {"mild": 8, "moderate": 18, "severe": 32}
CONTRAST_FACTOR = {"mild": 0.75, "moderate": 0.55, "severe": 0.35}


def apply_blur(img, severity):
    return img.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS[severity]))


def apply_rotation(img, severity):
    angle = random.uniform(-ROTATE_DEG[severity], ROTATE_DEG[severity])
    return img.rotate(angle, expand=False, fillcolor=(255, 255, 255))


def apply_jpeg(img, severity):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY[severity])
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_noise(img, severity):
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, NOISE_SIGMA[severity], arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def apply_glare(img, severity):
    img = img.copy()
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size
    r = {"mild": 90, "moderate": 150, "severe": 230}[severity]
    cx, cy = random.randint(int(w * 0.2), int(w * 0.8)), random.randint(int(h * 0.2), int(h * 0.8))
    alpha = {"mild": 90, "moderate": 150, "severe": 210}[severity]
    for i in range(r, 0, -4):
        a = int(alpha * (1 - i / r))
        draw.ellipse([cx - i, cy - i, cx + i, cy + i], fill=(255, 255, 255, a))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return img


def apply_low_contrast(img, severity):
    return ImageEnhance.Contrast(img).enhance(CONTRAST_FACTOR[severity])


DEGRADATIONS = {
    "gaussian_blur": apply_blur,
    "rotation": apply_rotation,
    "jpeg_compress": apply_jpeg,
    "gaussian_noise": apply_noise,
    "glare": apply_glare,
    "low_contrast": apply_low_contrast,
}


def main(limit: int = None):
    records = [json.loads(l) for l in open(CLEAN_DIR / "annotations.jsonl")]
    if limit:
        records = records[:limit]
    out_records = []

    for rec in records:
        img_path = CLEAN_DIR / "images" / rec["image"]
        img = Image.open(img_path).convert("RGB")

        for deg_name, deg_fn in DEGRADATIONS.items():
            for severity in SEVERITIES:
                degraded = deg_fn(img, severity)
                out_name = f"{Path(rec['image']).stem}__{deg_name}__{severity}.png"
                degraded.save(DEG_IMG_DIR / out_name)
                out_records.append({
                    "image": out_name,
                    "source_image": rec["image"],
                    "doc_type": rec["doc_type"],
                    "fields": rec["fields"],
                    "degradation": deg_name,
                    "severity": severity,
                })

    ann_path = DEG_DIR / "annotations.jsonl"
    with open(ann_path, "w") as f:
        for r in out_records:
            f.write(json.dumps(r) + "\n")

    print(f"Generated {len(out_records)} degraded images across "
          f"{len(DEGRADATIONS)} degradation types x {len(SEVERITIES)} severities")
    print(f"-> {ann_path}")


if __name__ == "__main__":
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit=limit)
