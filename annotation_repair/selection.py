"""Calibrated formula selection (paper, Section 2.2).

A formula's score is the class-exact edit precision of its top 10% among the calibration
candidates, ranked on their own: the share of those pixels whose edit would produce exactly the
clean label. The best formula becomes the round's correction policy. The clean labels are read
only on the calibration patches.
"""
from __future__ import annotations

import numpy as np

from . import masks
from .features import FEATURES, Pool
from .formula import FormulaError, evaluate

TOP_FRACTION = 0.10


def edit_targets(pool: Pool) -> np.ndarray:
    """The label each pool pixel would get if edited: its predicted class for bg2c, 0 for c2bg."""
    if pool.direction == "bg2c":
        return pool.features["pred_class"].astype(np.uint8)
    return np.zeros(len(pool), np.uint8)


def correct_edits(pool: Pool, clean_dir: str, rows: np.ndarray) -> np.ndarray:
    """For the given pool rows, whether the edit would give exactly the clean label."""
    rows = np.asarray(rows)
    target = edit_targets(pool)[rows]
    idx = pool.idx[rows]
    img = masks.image_of(idx)
    r, c = masks.row_col(idx)
    out = np.zeros(len(rows), bool)
    for iid in np.unique(img):
        sel = img == iid
        clean = masks.read_mask(clean_dir, int(iid))
        out[sel] = clean[r[sel], c[sel]] == target[sel]
    return out


def precision_at(score: np.ndarray, correct: np.ndarray, frac: float = TOP_FRACTION):
    """Precision of the top round(frac * n) rows; a stable sort sends ties to the lower row."""
    k = int(round(frac * len(score)))
    top = np.argsort(-score, kind="stable")[:k]
    return (float(correct[top].mean()) if k else float("nan")), k


def select_formula(candidates, pool: Pool, correct_cal: np.ndarray, n_valid=None) -> dict:
    """Score candidates on the calibration rows only and keep the most precise one (ties go to
    the first proposed). Formulas that fail to parse or evaluate are recorded and skipped. With
    n_valid set (blind search), drawing stops once that many formulas have evaluated."""
    cal = np.nonzero(pool.is_cal)[0]
    fc = pool.subset(cal)
    scored, invalid = [], []
    for cand in candidates:
        try:
            s = evaluate(cand["expression"], fc, FEATURES)
        except FormulaError as e:
            invalid.append({**cand, "error": str(e)})
            continue
        scored.append({**cand, "cal_precision": precision_at(s, correct_cal)[0]})
        if n_valid is not None and len(scored) == n_valid:
            break
    if not scored:
        raise RuntimeError(f"no candidate formula evaluated ({len(invalid)} refused)")
    best = max(scored, key=lambda r: r["cal_precision"])
    return {"selected": best, "scored": scored, "invalid": invalid,
            "n_pool": int(len(pool)), "n_cal": int(len(cal))}
