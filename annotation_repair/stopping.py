"""Break-even precision and the stopping rule (paper, Section 2.3).

With TP, FP and FN the foreground pixels of the current labels against the clean labels, binary
foreground Dice is D = 2TP / (2TP + FP + FN). A batch of background-to-cell edits with binary
precision p raises D exactly when p > D / 2, and a batch of cell-to-background edits when
p > 1 - D / 2, whatever the batch size.

The loop computes the threshold p* once, before any correction, from the noisy calibration
labels. Round 1 always runs; correction stops before the first round k > 1 whose selected formula
scores c_k < p* on calibration, so the stopping round is K = k - 1.
"""
from __future__ import annotations

from . import masks


def calibration_foreground_dice(clean_dir: str, noisy_dir: str, calibration_ids) -> dict:
    tp = fp = fn = 0
    for iid in sorted(calibration_ids):
        clean = masks.read_mask(clean_dir, iid)
        noisy = masks.read_mask(noisy_dir, iid)
        valid = (clean != masks.IGNORE) & (noisy != masks.IGNORE)
        cf, nf = (clean > 0) & valid, (noisy > 0) & valid
        tp += int((cf & nf).sum())
        fn += int((cf & ~nf).sum())
        fp += int((~cf & nf).sum())
    return {"dice_fg": 2 * tp / (2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn}


def break_even_precision(dice_fg: float, direction: str) -> float:
    if direction == "bg2c":
        return dice_fg / 2
    if direction == "c2bg":
        return 1 - dice_fg / 2
    raise ValueError(f"direction must be bg2c or c2bg, got {direction!r}")


def should_stop(round_k: int, cal_precision: float, pstar: float) -> bool:
    return round_k > 1 and cal_precision < pstar


def stop_round(cal_precisions, pstar: float) -> int:
    """Stopping round K from the calibration precisions c_1, c_2, ... of a chain."""
    for k in range(2, len(cal_precisions) + 1):
        if cal_precisions[k - 1] < pstar:
            return k - 1
    return len(cal_precisions)
