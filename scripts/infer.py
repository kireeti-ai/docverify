"""
DocVeriFy — Inference
======================
Runs the LoRA-fine-tuned Qwen2-VL model over the clean and degraded splits
and writes predictions in the JSONL format expected by evaluate.py.

Run this on Colab/Kaggle after train_lora.py has produced an adapter.

Usage:
    python infer.py --adapter_dir ../outputs/lora_adapter \
                     --clean_ann ../data/clean/annotations.jsonl \
                     --degraded_ann ../data/degraded/annotations.jsonl \
                     --output ../outputs/predictions.jsonl
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"


def load_model(adapter_dir):
    processor = AutoProcessor.from_pretrained(adapter_dir)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    return model, processor


@torch.no_grad()
def extract_field(model, processor, image_path, doc_type, field_name, device):
    image = Image.open(image_path).convert("RGB")
    question = (
        f"This is a {doc_type.replace('_', ' ')}. "
        f"Extract the value of the field '{field_name.replace('_', ' ')}'. "
        f"Reply with only the value, no extra text."
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)

    gen_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    gen_ids_trimmed = gen_ids[:, inputs["input_ids"].shape[1]:]
    output = processor.batch_decode(gen_ids_trimmed, skip_special_tokens=True)[0].strip()
    return output


def run_split(model, processor, ann_path, images_dir, device):
    preds = []
    for line in open(ann_path):
        rec = json.loads(line)
        img_path = Path(images_dir) / rec["image"]
        for field_name in rec["fields"].keys():
            pred = extract_field(model, processor, img_path, rec["doc_type"], field_name, device)
            preds.append({"image": rec["image"], "field_name": field_name, "prediction": pred})
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_dir", default="../outputs/lora_adapter")
    ap.add_argument("--clean_ann", default="../data/clean/annotations.jsonl")
    ap.add_argument("--clean_images", default="../data/clean/images")
    ap.add_argument("--degraded_ann", default="../data/degraded/annotations.jsonl")
    ap.add_argument("--degraded_images", default="../data/degraded/images")
    ap.add_argument("--output", default="../outputs/predictions.jsonl")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(args.adapter_dir)

    all_preds = []
    all_preds += run_split(model, processor, args.clean_ann, args.clean_images, device)
    all_preds += run_split(model, processor, args.degraded_ann, args.degraded_images, device)

    with open(args.output, "w") as f:
        for p in all_preds:
            f.write(json.dumps(p) + "\n")
    print(f"Wrote {len(all_preds)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
