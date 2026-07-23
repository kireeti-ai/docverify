"""
DocVeriFy — Inference (CLI entry point)
========================================
Runs the LoRA-fine-tuned Qwen2-VL model over the clean and degraded splits
and writes predictions in the JSONL format expected by evaluate.py.

Run this on Colab/Kaggle after train_lora.py has produced an adapter.

Usage:
    python infer.py --adapter_dir ../outputs/lora_adapter \
                    --clean_ann ../data/clean/annotations.jsonl \
                    --degraded_ann ../data/degraded/annotations.jsonl \
                    --output ../outputs/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow ``import docverify`` when running directly from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------


def load_model(adapter_dir: str) -> tuple:
    """Loads base model with FlashAttention-2 or SDPA backend and wraps with LoRA."""
    processor = AutoProcessor.from_pretrained(adapter_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto",
            attn_implementation="flash_attention_2" if device == "cuda" else "sdpa",
        )
    except Exception:
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto",
        )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    return model, processor


@torch.no_grad()
def extract_fields_batched(
    model,
    processor,
    image_path: Path,
    doc_type: str,
    field_names: list[str],
    device: str,
) -> list[str]:
    """Processes all fields for a single image in a single batched model call."""
    if not field_names:
        return []

    # Load image once
    image = Image.open(image_path).convert("RGB")
    
    # Build questions and prompts for all fields
    prompts = []
    images = []
    for f in field_names:
        question = (
            f"This is a {doc_type.replace('_', ' ')}. "
            f"Extract the value of the field '{f.replace('_', ' ')}'. "
            f"Reply with only the value, no extra text."
        )
        messages = [{"role": "user", "content": [{"type": "image"},
                                                  {"type": "text", "text": question}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)
        prompts.append(prompt)
        images.append(image)

    # Batch process through processor
    inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True).to(device)

    # Batched generate
    gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    trimmed = gen_ids[:, inputs["input_ids"].shape[1]:]
    outputs = processor.batch_decode(trimmed, skip_special_tokens=True)
    return [o.strip() for o in outputs]


def run_split(
    model,
    processor,
    ann_path: str,
    images_dir: str,
    device: str,
) -> list[dict]:
    """Runs inference over all (image, field) pairs in batches."""
    preds: list[dict] = []
    for line in open(ann_path):
        rec      = json.loads(line)
        img_path = Path(images_dir) / rec["image"]
        field_names = list(rec["fields"].keys())
        
        # Batch extract all fields for this document
        outputs = extract_fields_batched(model, processor, img_path,
                                         rec["doc_type"], field_names, device)
        for f, val in zip(field_names, outputs):
            preds.append({"image": rec["image"], "field_name": f,
                          "prediction": val})
    return preds


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="DocVeriFy inference")
    ap.add_argument("--adapter_dir",      default="../outputs/lora_adapter")
    ap.add_argument("--clean_ann",        default="../data/clean/annotations.jsonl")
    ap.add_argument("--clean_images",     default="../data/clean/images")
    ap.add_argument("--degraded_ann",     default="../data/degraded/annotations.jsonl")
    ap.add_argument("--degraded_images",  default="../data/degraded/images")
    ap.add_argument("--output",           default="../outputs/predictions.jsonl")
    args = ap.parse_args()

    device            = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor  = load_model(args.adapter_dir)

    all_preds  = run_split(model, processor, args.clean_ann,
                           args.clean_images, device)
    all_preds += run_split(model, processor, args.degraded_ann,
                           args.degraded_images, device)

    with open(args.output, "w") as f:
        for p in all_preds:
            f.write(json.dumps(p) + "\n")
    print(f"Wrote {len(all_preds)} predictions → {args.output}")


if __name__ == "__main__":
    main()
