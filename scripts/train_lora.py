"""
DocVeriFy — LoRA Fine-Tuning of Qwen2-VL-2B-Instruct
======================================================
Fine-tunes a small open-weight Vision-Language Model with PEFT/LoRA to
perform structured field extraction from document images (ID cards,
invoices), framed as a VQA-style task:

    Image + "Extract the following field: {field_name}"  -> field value

RUN THIS ON COLAB / KAGGLE (free T4/A100 GPU), NOT in a plain CPU sandbox.
Requires internet access to huggingface.co, which this dev container does
not have — the rest of the DocVeriFy pipeline (data gen, degradation,
eval harness) was built and tested locally without needing model weights;
this script is the piece that needs a real GPU + HF Hub access to execute.

Install (Colab):
    !pip install -q transformers accelerate peft bitsandbytes datasets pillow

Usage:
    python train_lora.py --data_dir ../data/clean --output_dir ../outputs/lora_adapter
"""
import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"


class DocFieldDataset(Dataset):
    """
    Turns each (image, field_name, field_value) pair into a single-turn
    VQA-style training example. One document with 6 fields yields 6
    training examples, which also acts as light data augmentation.
    """

    def __init__(self, data_dir: Path, processor):
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.examples = []

        records = [json.loads(l) for l in open(self.data_dir / "annotations.jsonl")]
        for rec in records:
            for field_name, field_value in rec["fields"].items():
                self.examples.append({
                    "image_path": self.data_dir / "images" / rec["image"],
                    "doc_type": rec["doc_type"],
                    "field_name": field_name,
                    "field_value": field_value,
                })
        random.shuffle(self.examples)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        image = Image.open(ex["image_path"]).convert("RGB")
        question = (
            f"This is a {ex['doc_type'].replace('_', ' ')}. "
            f"Extract the value of the field '{ex['field_name'].replace('_', ' ')}'. "
            f"Reply with only the value, no extra text."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        target = ex["field_value"]
        return {"image": image, "prompt": prompt, "target": target}


def collate_fn(batch, processor, max_length=256):
    images = [b["image"] for b in batch]
    full_texts = [b["prompt"] + b["target"] + processor.tokenizer.eos_token for b in batch]

    enc = processor(
        text=full_texts,
        images=images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    # Mask the prompt portion so loss is only computed on the target answer.
    labels = enc["input_ids"].clone()
    for i, b in enumerate(batch):
        prompt_enc = processor(text=[b["prompt"]], images=[b["image"]], return_tensors="pt")
        prompt_len = prompt_enc["input_ids"].shape[1]
        labels[i, :prompt_len] = -100
    labels[enc["input_ids"] == processor.tokenizer.pad_token_id] = -100
    enc["labels"] = labels
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../data/clean")
    ap.add_argument("--output_dir", type=str, default="../outputs/lora_adapter")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto",
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset = DocFieldDataset(args.data_dir, processor)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = (len(loader) // args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.03 * total_steps), num_training_steps=total_steps)

    model.train()
    step = 0
    for epoch in range(args.epochs):
        running_loss = 0.0
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            running_loss += loss.item()

            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 10 == 0:
                    print(f"epoch {epoch} step {step} loss {running_loss:.4f}")
                running_loss = 0.0

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
