"""
DocVeriFy — LoRA Fine-Tuning (CLI entry point)
===============================================
Thin wrapper around the docverify package.  All dataset, checkpointing,
and metrics logic lives in docverify/*.

Install (Colab):
    !pip install -q transformers accelerate peft bitsandbytes datasets pillow tqdm

Usage:
    python train_lora.py --data_dir ../data/clean --output_dir ../outputs/lora_adapter
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow ``import docverify`` when running directly from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model

from docverify.dataset import DocFieldDataset, collate_fn
from docverify.checkpointing import (
    find_latest_checkpoint,
    save_checkpoint,
    load_checkpoint,
    save_best_adapter,
)
from docverify.metrics import EpochStats, save_metrics, fmt_duration


class CollateWrapper:
    """Pickleable wrapper for DataLoader collate function."""
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        return collate_fn(batch, self.processor)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_ID       = "Qwen/Qwen2-VL-2B-Instruct"
GRAD_CLIP_NORM = 1.0
WARMUP_RATIO   = 0.05
LOG_INTERVAL   = 100   # optimizer steps between tqdm postfix updates


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DocVeriFy LoRA fine-tuning")
    ap.add_argument("--data_dir",   default="../data/clean")
    ap.add_argument("--output_dir", default="../outputs/lora_adapter")
    ap.add_argument("--epochs",     type=int,   default=3)
    ap.add_argument("--batch_size", type=int,   default=2)
    ap.add_argument("--grad_accum", type=int,   default=8)
    ap.add_argument("--lr",         type=float, default=2e-4)
    ap.add_argument("--lora_r",     type=int,   default=16)
    ap.add_argument("--lora_alpha", type=int,   default=32)
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> None:
    output_dir   = Path(args.output_dir)
    outputs_root = output_dir.parent
    ckpt_root    = outputs_root / "checkpoints"
    best_dir     = outputs_root / "best_adapter"
    metrics_path = outputs_root / "train_metrics.json"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Model & processor
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto",
            attn_implementation="flash_attention_2" if device == "cuda" else "sdpa",
        )
    except Exception:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto",
        )

    # LoRA config — unchanged
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    if device == "cuda":
        model.gradient_checkpointing_enable()

    # Dataset & loader
    dataset = DocFieldDataset(args.data_dir, processor)
    collate_wrapper = CollateWrapper(processor)
    loader  = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_wrapper,
        num_workers=4 if device == "cuda" else 0,
        pin_memory=True if device == "cuda" else False,
        persistent_workers=True if device == "cuda" else False,
    )

    # Optimizer & scheduler
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True if device == "cuda" else False)
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps_per_epoch  = max(1, len(loader) // args.grad_accum)
    total_steps      = steps_per_epoch * args.epochs
    warmup_steps     = max(1, int(WARMUP_RATIO * total_steps))
    scheduler        = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # Resume state
    start_epoch:  int         = 0
    global_step:  int         = 0
    loss_history: list[float] = []
    metrics_log:  list[dict]  = []
    best_loss:    float       = float("inf")
    best_epoch:   int         = -1

    latest_ckpt = find_latest_checkpoint(ckpt_root)
    if latest_ckpt:
        start_epoch, global_step, loss_history = load_checkpoint(
            latest_ckpt, optimizer, scheduler
        )
        print(f"Resuming from epoch {start_epoch + 1}")
        if metrics_path.exists():
            import json
            with open(metrics_path) as f:
                metrics_log = json.load(f)
            if metrics_log:
                best_entry = min(metrics_log, key=lambda m: m["avg_loss"])
                best_loss  = best_entry["avg_loss"]
                best_epoch = best_entry["epoch"]
    else:
        print("Starting fresh training")

    # Training loop
    training_start = time.time()
    model.train()
    epoch = start_epoch

    try:
        for epoch in range(start_epoch, args.epochs):
            epoch_start  = time.time()
            epoch_losses: list[float] = []
            running_loss: float       = 0.0

            pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                        unit="batch", dynamic_ncols=True)

            for i, batch in enumerate(pbar):
                batch   = {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v for k, v in batch.items()}
                outputs = model(**batch)
                loss    = outputs.loss / args.grad_accum
                loss.backward()
                running_loss += loss.item()

                if (i + 1) % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                    global_step += 1
                    step_loss    = running_loss * args.grad_accum
                    epoch_losses.append(step_loss)
                    loss_history.append(step_loss)
                    running_loss = 0.0

                    if global_step % LOG_INTERVAL == 0:
                        elapsed = time.time() - epoch_start
                        frac    = (i + 1) / max(len(loader), 1)
                        eta     = (elapsed / frac - elapsed) if frac > 0 else 0.0
                        pbar.set_postfix({
                            "loss":    f"{step_loss:.4f}",
                            "lr":      f"{scheduler.get_last_lr()[0]:.2e}",
                            "elapsed": fmt_duration(elapsed),
                            "ETA":     fmt_duration(eta),
                        })

            pbar.close()

            # Epoch stats
            stats = EpochStats.compute(epoch + 1, epoch_losses,
                                       time.time() - epoch_start, global_step)
            print(stats.pretty(args.epochs))
            metrics_log.append(stats.to_dict())
            save_metrics(metrics_log, metrics_path)

            # Best model
            if stats.avg_loss < best_loss:
                best_loss  = stats.avg_loss
                best_epoch = epoch + 1
                save_best_adapter(model, processor, best_dir)

            # Checkpoint
            ckpt_path = save_checkpoint(epoch + 1, global_step, model, processor,
                                        optimizer, scheduler, loss_history, ckpt_root)
            print(f"   Checkpoint saved → {ckpt_path}")

    except (KeyboardInterrupt, RuntimeError):
        print("Training interrupted.")
        try:
            save_checkpoint(epoch + 1, global_step, model, processor,
                            optimizer, scheduler, loss_history, ckpt_root)
            print("Checkpoint saved.")
        except Exception as e:
            print(f"Could not save emergency checkpoint: {e}")
        raise

    # Final save for infer.py compatibility
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"\nSaved LoRA adapter to {output_dir}")

    total_time = time.time() - training_start
    print(
        f"\n{'='*55}\n  Training completed\n{'='*55}\n"
        f"  Total epochs  : {args.epochs}\n"
        f"  Total steps   : {global_step}\n"
        f"  Total time    : {fmt_duration(total_time)}\n"
        f"  Best epoch    : {best_epoch}\n"
        f"  Best loss     : {best_loss:.4f}\n"
        f"  Checkpoints   : {ckpt_root}\n"
        f"  Best adapter  : {best_dir}\n"
        f"  Final adapter : {output_dir}\n"
        f"{'='*55}"
    )


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
