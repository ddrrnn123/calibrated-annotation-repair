"""Label Dice and edit precision against clean labels (paper, Section 3.3).

Dice follows CASC-AI: the mean of background and foreground Dice, from pixel counts pooled over
all images, with a smoothing term of 1. A predicted cell pixel counts as foreground whatever its
class. Pixels that are IGNORE in either mask are left out.
"""
from __future__ import annotations

import numpy as np

from . import masks


def confusion(truth: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """n_classes x n_classes counts, rows = truth, columns = prediction."""
    ok = (truth != masks.IGNORE) & (pred != masks.IGNORE)
    t, p = truth[ok].astype(np.int64), pred[ok].astype(np.int64)
    return np.bincount(t * n_classes + p, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes).astype(np.float64)


def bgfg_dice(cm: np.ndarray) -> dict:
    m = np.asarray(cm, np.float64)
    tn, fn, fp, tp = m[0, 0], m[1:, 0].sum(), m[0, 1:].sum(), m[1:, 1:].sum()

    def d(hit, a, b, smooth):
        den = a + b + smooth
        return float(2.0 * hit / den) if den else 1.0
    return {"dice": (d(tn, tn + fn, tn + fp, 1.0) + d(tp, tp + fp, tp + fn, 1.0)) / 2.0,
            "dice_fg": d(tp, tp + fp, tp + fn, 0.0), "dice_bg": d(tn, tn + fn, tn + fp, 0.0)}


def label_quality(clean_dir: str, noisy_dir: str, labels_dir: str, image_ids, n_classes: int = 7) -> dict:
    """Label Dice of the noisy and of the corrected labels, and the outcome of every edit.

    An edit is a pixel whose corrected label differs from its noisy label. It is fixed if the
    noisy label was wrong and the edit gives the clean label, broken if the noisy label was right
    and the edit makes it wrong, and neutral otherwise. Edit precision = fixed / all edits.
    """
    cm_noisy = np.zeros((n_classes, n_classes))
    cm_corr = np.zeros((n_classes, n_classes))
    fixed = broken = neutral = 0
    for iid in sorted(image_ids):
        clean = masks.read_mask(clean_dir, iid)
        noisy = masks.read_mask(noisy_dir, iid)
        corr = masks.read_mask(labels_dir, iid)
        cm_noisy += confusion(clean, noisy, n_classes)
        cm_corr += confusion(clean, corr, n_classes)
        edited = corr != noisy
        if edited.any():
            was_wrong = (noisy != clean) & (clean != masks.IGNORE)
            abst = edited & (corr == masks.IGNORE)
            f = edited & ~abst & was_wrong & (corr == clean)
            b = edited & ~abst & ~was_wrong & (corr != clean) & (corr != masks.IGNORE)
            fixed += int(f.sum())
            broken += int(b.sum())
            neutral += int((edited & ~abst & ~f & ~b).sum())
    n = fixed + broken + neutral
    return {"noisy": bgfg_dice(cm_noisy), "corrected": bgfg_dice(cm_corr),
            "edits": {"fixed": fixed, "broken": broken, "neutral": neutral, "n_edits": n,
                      "edit_precision": fixed / n if n else 0.0},
            "images": len(image_ids)}
