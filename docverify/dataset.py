"""
docverify.dataset
=================
PyTorch Dataset and collation for the VQA-style field-extraction task.
Each (image, field_name, field_value) triple becomes one training example.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class DocFieldDataset(Dataset):
    """
    Turns each (image, field_name, field_value) pair into a single-turn
    VQA-style training example.  One document with 6 fields yields 6
    training examples, which also acts as light data augmentation.
    """

    def __init__(self, data_dir: Path, processor) -> None:
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.examples: list[dict] = []

        records = [json.loads(l) for l in open(self.data_dir / "annotations.jsonl")]
        for rec in records:
            for field_name, field_value in rec["fields"].items():
                self.examples.append(
                    {
                        "image_path": self.data_dir / "images" / rec["image"],
                        "doc_type": rec["doc_type"],
                        "field_name": field_name,
                        "field_value": field_value,
                    }
                )
        random.shuffle(self.examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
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
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return {"image": image, "prompt": prompt, "target": ex["field_value"]}


def collate_fn(batch: list[dict], processor, max_length: int = 256) -> dict:
    """
    Encodes a batch of (image, prompt, target) examples.
    Loss is masked over the prompt tokens so the model only learns to
    predict the answer span.
    """
    images = [b["image"] for b in batch]
    full_texts = [
        b["prompt"] + b["target"] + processor.tokenizer.eos_token for b in batch
    ]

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
        # Calculate prompt length by subtracting the target tokens length from the non-padded sequence length
        target_text = b["target"] + processor.tokenizer.eos_token
        target_ids = processor.tokenizer(target_text, add_special_tokens=False)["input_ids"]
        
        # Get the number of non-pad tokens for this batch element
        non_pad_len = (enc["attention_mask"][i] == 1).sum().item()
        prompt_len = max(0, non_pad_len - len(target_ids))
        labels[i, :prompt_len] = -100
        
    labels[enc["input_ids"] == processor.tokenizer.pad_token_id] = -100
    enc["labels"] = labels
    return enc
