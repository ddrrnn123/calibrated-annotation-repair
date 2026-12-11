"""The 13 training-dynamics signals (paper, Table 3).

With d_t = 1 - p_label at checkpoint t, every signal is oriented so that a larger value means the
model contradicted the label more, except `memorization`, which can be negative. The early and
late windows are the first and last three of the ten checkpoints. The five combinations average
the percentile ranks of their parts over the candidates.
"""
from __future__ import annotations

import numpy as np

SIGNALS = (
    "final_disagree", "disagree_mean", "disagree_max", "disagree_early", "disagree_late",
    "memorization", "frac_disagree", "pred_persistence", "combo_early_max_mem",
    "combo_early_max", "combo_mean_persist", "combo_early_persist", "combo_late_persist",
)
COMBOS = {
    "combo_early_max_mem": ("disagree_early", "disagree_max", "memorization"),
    "combo_early_max": ("disagree_early", "disagree_max"),
    "combo_mean_persist": ("disagree_mean", "pred_persistence"),
    "combo_early_persist": ("disagree_early", "pred_persistence"),
    "combo_late_persist": ("disagree_late", "pred_persistence"),
}


def _ranknorm(x: np.ndarray, precision: str) -> np.ndarray:
    """Percentile rank in [0, 1]. The division by n - 1 is done in float64 or float32 on purpose,
    because the two give values that differ in the last float32 bit (see compute_signals)."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float32)
    r[order] = np.arange(len(x), dtype=np.float32)
    d = max(len(x) - 1, 1)
    if precision == "float64":
        return r.astype(np.float64) / d
    if precision == "float32":
        return r / np.float32(d)
    raise ValueError(f"precision must be float64 or float32, got {precision!r}")


def _combine(ranks: list, precision: str) -> np.ndarray:
    total = ranks[0].copy()
    for r in ranks[1:]:
        total += r
    k = np.float64(len(ranks)) if precision == "float64" else np.float32(len(ranks))
    return (total / k).astype(np.float32)


def compute_signals(traj: dict, early_frac: float = 0.34, late_frac: float = 0.34,
                    rank_precision: str = "float64") -> dict:
    """Signals for every candidate row of `traj` (dynamics.load_trajectories), as float32.

    rank_precision sets the arithmetic of the five rank combinations. The paper's rounds 2 to 10
    were computed with float64 ranks and its round 1 with float32 ranks (the result of a NumPy 1
    to 2 difference in type promotion, now made explicit), and the two differ only in the last
    float32 bit. Pass "float32" to reproduce the paper's round 1 exactly.
    """
    p_label = traj["p_label"].astype(np.float32) / 255.0
    p_pred = traj["p_pred"].astype(np.float32) / 255.0
    pred, label = traj["pred"], traj["label"]
    e = p_label.shape[0]
    n_early = max(1, int(round(e * early_frac)))
    n_late = max(1, int(round(e * late_frac)))
    disagree = 1.0 - p_label
    differs = pred != label[None, :]
    s = {
        "final_disagree": disagree[-1],
        "disagree_mean": disagree.mean(axis=0),
        "disagree_max": disagree.max(axis=0),
        "disagree_early": disagree[:n_early].mean(axis=0),
        "disagree_late": disagree[-n_late:].mean(axis=0),
        "memorization": disagree[:n_early].mean(axis=0) - disagree[-n_late:].mean(axis=0),
        "frac_disagree": differs.mean(axis=0).astype(np.float32),
        "pred_persistence": np.where(
            differs.any(axis=0),
            (p_pred * differs).sum(axis=0) / np.maximum(differs.sum(axis=0), 1),
            0.0).astype(np.float32),
    }
    for name, parts in COMBOS.items():
        s[name] = _combine([_ranknorm(s[p].astype(np.float64), rank_precision) for p in parts], rank_precision)
    return {k: s[k].astype(np.float32) for k in SIGNALS}
