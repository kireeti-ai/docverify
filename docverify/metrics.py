"""
docverify.metrics
=================
Utilities for tracking, displaying, and persisting training metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class EpochStats:
    """Aggregated loss statistics for a single training epoch."""

    epoch: int
    avg_loss: float
    min_loss: float
    max_loss: float
    duration_seconds: float
    global_step: int

    @classmethod
    def compute(
        cls,
        epoch: int,
        losses: list[float],
        duration_seconds: float,
        global_step: int,
    ) -> "EpochStats":
        """Build an EpochStats from a list of per-step losses."""
        if losses:
            return cls(
                epoch=epoch,
                avg_loss=sum(losses) / len(losses),
                min_loss=min(losses),
                max_loss=max(losses),
                duration_seconds=round(duration_seconds, 2),
                global_step=global_step,
            )
        return cls(
            epoch=epoch,
            avg_loss=float("nan"),
            min_loss=float("nan"),
            max_loss=float("nan"),
            duration_seconds=round(duration_seconds, 2),
            global_step=global_step,
        )

    def pretty(self, total_epochs: int) -> str:
        """Returns a human-readable summary string."""
        return (
            f"\n── Epoch {self.epoch}/{total_epochs} summary ──\n"
            f"   Avg loss : {self.avg_loss:.4f}\n"
            f"   Min loss : {self.min_loss:.4f}\n"
            f"   Max loss : {self.max_loss:.4f}\n"
            f"   Duration : {fmt_duration(self.duration_seconds)}"
        )

    def to_dict(self) -> dict:
        return asdict(self)


def fmt_duration(seconds: float) -> str:
    """Formats a duration as ``Xh Ym Zs`` / ``Xm Ys`` / ``Zs``."""
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def save_metrics(metrics_log: list[dict], out_path: Path) -> None:
    """Writes the cumulative per-epoch metrics list to *out_path* as JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics_log, f, indent=2)
