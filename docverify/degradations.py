"""
docverify.degradations
======================
Image degradation functions that simulate real-world scan and capture
conditions.  Each function accepts a PIL Image and a severity string
(``"mild"`` | ``"moderate"`` | ``"severe"``) and returns a degraded copy.

Degradation types
-----------------
- gaussian_blur   : out-of-focus phone camera capture
- rotation        : skewed / crooked scans (+/- up to 15 deg)
- jpeg_compress   : heavy compression artefacts (low quality)
- gaussian_noise  : low-light sensor noise
- glare           : specular highlight from lamination / light source
- low_contrast    : faded / worn documents or poor scanner exposure
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

# ---------------------------------------------------------------------------
# Severity parameter tables
# ---------------------------------------------------------------------------

SEVERITIES: list[str] = ["mild", "moderate", "severe"]

BLUR_RADIUS: dict[str, float] = {"mild": 1.2, "moderate": 2.5, "severe": 4.5}
ROTATE_DEG: dict[str, int]   = {"mild": 3,   "moderate": 8,   "severe": 15}
JPEG_QUALITY: dict[str, int] = {"mild": 45,  "moderate": 25,  "severe": 12}
NOISE_SIGMA: dict[str, int]  = {"mild": 8,   "moderate": 18,  "severe": 32}
GLARE_RADIUS: dict[str, int] = {"mild": 90,  "moderate": 150, "severe": 230}
GLARE_ALPHA: dict[str, int]  = {"mild": 90,  "moderate": 150, "severe": 210}
CONTRAST_FACTOR: dict[str, float] = {"mild": 0.75, "moderate": 0.55, "severe": 0.35}


# ---------------------------------------------------------------------------
# Degradation functions
# ---------------------------------------------------------------------------


def apply_blur(img: Image.Image, severity: str) -> Image.Image:
    """Gaussian blur simulating out-of-focus capture."""
    return img.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS[severity]))


def apply_rotation(img: Image.Image, severity: str) -> Image.Image:
    """Random rotation simulating a crooked scan."""
    angle = random.uniform(-ROTATE_DEG[severity], ROTATE_DEG[severity])
    return img.rotate(angle, expand=False, fillcolor=(255, 255, 255))


def apply_jpeg(img: Image.Image, severity: str) -> Image.Image:
    """JPEG re-compression at low quality to introduce blocking artefacts."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY[severity])
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_noise(img: Image.Image, severity: str) -> Image.Image:
    """Additive Gaussian noise simulating sensor noise in low light."""
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, NOISE_SIGMA[severity], arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def apply_glare(img: Image.Image, severity: str) -> Image.Image:
    """Radial glare overlay simulating specular highlights from lamination."""
    img = img.copy()
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size
    r = GLARE_RADIUS[severity]
    alpha = GLARE_ALPHA[severity]
    cx = random.randint(int(w * 0.2), int(w * 0.8))
    cy = random.randint(int(h * 0.2), int(h * 0.8))
    for i in range(r, 0, -4):
        a = int(alpha * (1 - i / r))
        draw.ellipse([cx - i, cy - i, cx + i, cy + i], fill=(255, 255, 255, a))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def apply_low_contrast(img: Image.Image, severity: str) -> Image.Image:
    """Contrast reduction simulating faded or worn documents."""
    return ImageEnhance.Contrast(img).enhance(CONTRAST_FACTOR[severity])


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

DEGRADATIONS: dict[str, Callable[[Image.Image, str], Image.Image]] = {
    "gaussian_blur":  apply_blur,
    "rotation":       apply_rotation,
    "jpeg_compress":  apply_jpeg,
    "gaussian_noise": apply_noise,
    "glare":          apply_glare,
    "low_contrast":   apply_low_contrast,
}


# ---------------------------------------------------------------------------
# High-level helper
# ---------------------------------------------------------------------------


def degrade_record(
    rec: dict,
    clean_img_dir: Path,
    out_img_dir: Path,
) -> list[dict]:
    """
    Applies every degradation × every severity to a single annotation record.

    Parameters
    ----------
    rec:          One annotation dict (``{image, doc_type, fields, ...}``).
    clean_img_dir: Directory containing the source clean image.
    out_img_dir:  Directory where degraded images will be saved.

    Returns
    -------
    List of new annotation dicts, one per (degradation, severity) pair.
    """
    img = Image.open(clean_img_dir / rec["image"]).convert("RGB")
    out_records: list[dict] = []

    for deg_name, deg_fn in DEGRADATIONS.items():
        for severity in SEVERITIES:
            degraded = deg_fn(img, severity)
            stem = Path(rec["image"]).stem
            out_name = f"{stem}__{deg_name}__{severity}.png"
            degraded.save(out_img_dir / out_name)
            out_records.append(
                {
                    "image":        out_name,
                    "source_image": rec["image"],
                    "doc_type":     rec["doc_type"],
                    "fields":       rec["fields"],
                    "degradation":  deg_name,
                    "severity":     severity,
                }
            )

    return out_records
