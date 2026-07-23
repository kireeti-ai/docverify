"""
docverify.checkpointing
=======================
Utilities for saving and loading training checkpoints so training can be
interrupted and resumed without losing progress.

Checkpoint layout (one directory per epoch):

    outputs/checkpoints/epoch_N/
        adapter_config.json   )
        adapter_model.bin     )  LoRA adapter (model.save_pretrained)
        ...                   )
        tokenizer files       )  processor.save_pretrained
        optimizer.pt              optimizer.state_dict()
        scheduler.pt              scheduler.state_dict()
        state.json                {epoch, global_step, loss_history}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch


def epoch_ckpt_dir(ckpt_root: Path, epoch: int) -> Path:
    """Returns the checkpoint directory path for a given epoch number."""
    return ckpt_root / f"epoch_{epoch}"


def find_latest_checkpoint(ckpt_root: Path) -> Optional[Path]:
    """
    Scans *ckpt_root* for ``epoch_N`` directories that contain a valid
    ``state.json``.  Returns the path with the highest epoch number, or
    ``None`` if no resumable checkpoint exists.
    """
    if not ckpt_root.exists():
        return None

    candidates: list[tuple[int, Path]] = []
    for p in ckpt_root.iterdir():
        if p.is_dir() and p.name.startswith("epoch_") and (p / "state.json").exists():
            try:
                epoch_num = int(p.name.split("_")[1])
                candidates.append((epoch_num, p))
            except (IndexError, ValueError):
                pass

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def save_checkpoint(
    epoch: int,
    global_step: int,
    model,
    processor,
    optimizer: torch.optim.Optimizer,
    scheduler,
    loss_history: list[float],
    ckpt_root: Path,
) -> Path:
    """
    Saves a complete, resumable training checkpoint under
    ``ckpt_root/epoch_{epoch}/``.

    Saved artefacts
    ---------------
    * LoRA adapter weights  (via ``model.save_pretrained``)
    * Processor / tokenizer (via ``processor.save_pretrained``)
    * optimizer.pt          — ``optimizer.state_dict()``
    * scheduler.pt          — ``scheduler.state_dict()``
    * state.json            — epoch, global_step, loss_history
    """
    epoch_dir = epoch_ckpt_dir(ckpt_root, epoch)
    epoch_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(epoch_dir)
    processor.save_pretrained(epoch_dir)
    torch.save(optimizer.state_dict(), epoch_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), epoch_dir / "scheduler.pt")

    state = {
        "epoch": epoch,
        "global_step": global_step,
        "loss_history": loss_history,
    }
    with open(epoch_dir / "state.json", "w") as f:
        json.dump(state, f, indent=2)

    return epoch_dir


def load_checkpoint(
    ckpt_path: Path,
    optimizer: torch.optim.Optimizer,
    scheduler,
) -> tuple[int, int, list[float]]:
    """
    Restores optimizer and scheduler states from *ckpt_path*.
    Returns ``(start_epoch, global_step, loss_history)`` so training
    resumes from the epoch *after* the saved one.
    """
    optimizer.load_state_dict(
        torch.load(ckpt_path / "optimizer.pt", map_location="cpu")
    )
    scheduler.load_state_dict(
        torch.load(ckpt_path / "scheduler.pt", map_location="cpu")
    )
    with open(ckpt_path / "state.json") as f:
        state = json.load(f)

    # Resume from the epoch *after* the one that was saved (saved epoch is 1-based, which perfectly matches the next 0-based index)
    return state["epoch"], state["global_step"], state["loss_history"]


def save_best_adapter(model, processor, best_dir: Path) -> None:
    """Saves the adapter + processor to *best_dir* as the new best model."""
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    processor.save_pretrained(best_dir)
    print("  New best checkpoint saved.")
