"""The candidate pool and its 27 features (paper, Section 2.1 and Table 3).

The pool holds the candidate pixels editable in the round's direction: for background-to-cell
(`bg2c`) the background pixels that the last checkpoint predicts as a cell class, and for
cell-to-background (`c2bg`) the labeled cell pixels. Each pool pixel gets the 13 training-dynamics
signals plus 14 spatial-context features, computed from the current labels and the model's own
output only. No feature reads the clean labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import masks
from .formula import rank
from .signals import SIGNALS

CONTEXT_FEATURES = {
    "area": "pixels in this pixel's region (8-connected group of candidate pixels)",
    "log_area": "log1p(area)",
    "bbox_fill": "region area / region bounding-box area",
    "aspect": "region bounding-box long side / short side",
    "purity": "share of the region's pixels predicted as the region's most common class",
    "n_pred_classes": "number of distinct predicted classes inside the region",
    "region_disagree_mean": "mean of disagree_mean over the region",
    "dist_label_edge": ("distance in pixels to the nearest labelled-cell edge: for a background "
                        "pixel, to the nearest labelled cell; for a cell pixel, to the nearest "
                        "background"),
    "touching_cell_area": ("area of the labelled cell containing this pixel, or of the nearest "
                           "labelled cell for a background pixel (0 if the image has none)"),
    "local_flag_density": "share of the 5x5 window around the pixel that is also a candidate",
    "local_disagree_mean": "mean disagree_mean over the candidate pixels in the 5x5 window",
    "neighbor_pred_agreement": "share of the 8 neighbours predicted as the same class as this pixel",
    "p_pred": "final-epoch probability of the model's predicted class",
    "pred_class": "final-epoch predicted class index (0 = background, 1..6 = cell classes)",
}
FEATURES = tuple(SIGNALS) + tuple(CONTEXT_FEATURES)
SUMMARY_SAMPLE = 400_000
SUMMARY_SEED = 42


@dataclass
class Pool:
    idx: np.ndarray            # (n,) pixel ids, ascending
    label: np.ndarray          # (n,) current label of each pool pixel
    is_cal: np.ndarray         # (n,) pixel lies on a calibration patch
    features: dict             # name -> (n,) float32, the 27 FEATURES
    direction: str

    def __len__(self) -> int:
        return len(self.idx)

    def subset(self, rows: np.ndarray) -> dict:
        return {k: v[rows] for k, v in self.features.items()}


def eligible(label: np.ndarray, pred: np.ndarray, direction: str) -> np.ndarray:
    if direction == "bg2c":
        return (label == 0) & (pred > 0)
    if direction == "c2bg":
        return label != 0
    raise ValueError(f"direction must be bg2c or c2bg, got {direction!r}")


def build_pool(traj: dict, signals: dict, labels_dir: str, direction: str,
               calibration_ids) -> Pool:
    """Pool and features for one round.

    traj, signals   dynamics.load_trajectories and signals.compute_signals on the log of the
                    model trained on the current labels
    labels_dir      the current labels (the ones that model was trained on)
    calibration_ids image ids of the calibration patches
    """
    idx, lab = traj["idx"], traj["label"]
    pred_all = traj["pred"][-1]                         # last checkpoint, every candidate present
    ppred_all = traj["p_pred"][-1]
    dm_all = signals["disagree_mean"].astype(np.float32)
    el_all = eligible(lab, pred_all, direction)
    rows = np.nonzero(el_all)[0]
    pidx = idx[rows]
    n = len(rows)
    out = {s: signals[s][rows].astype(np.float32) for s in SIGNALS}
    for k in CONTEXT_FEATURES:
        out[k] = np.zeros(n, np.float32)
    out["p_pred"] = ppred_all[rows].astype(np.float32) / 255.0
    out["pred_class"] = pred_all[rows].astype(np.float32)
    img = masks.image_of(pidx)
    is_cal = np.isin(img, np.array(sorted(calibration_ids)))

    f_img = masks.image_of(idx)
    eight = np.ones((3, 3), bool)
    for iid in np.unique(img):
        g0, g1 = np.searchsorted(img, [iid, iid + 1])
        f0, f1 = np.searchsorted(f_img, [iid, iid + 1])
        cur = masks.read_mask(labels_dir, int(iid))
        h, w = cur.shape
        # predicted-class map: the log holds the candidates; elsewhere the model agreed
        # confidently with the label, so the label stands in for its prediction
        P = cur.copy()
        P[P == masks.IGNORE] = 0
        fr, fc = masks.row_col(idx[f0:f1])
        P[fr, fc] = pred_all[f0:f1]
        E = np.zeros((h, w), bool)
        S = np.zeros((h, w), np.float32)
        el = el_all[f0:f1]
        E[fr[el], fc[el]] = True
        S[fr[el], fc[el]] = dm_all[f0:f1][el]
        gr, gc = masks.row_col(pidx[g0:g1])
        sl = slice(g0, g1)

        # regions: 8-connected groups of pool pixels
        reg, nreg = ndimage.label(E, structure=eight)
        area = np.bincount(reg.ravel(), minlength=nreg + 1).astype(np.float32)
        hh = np.ones(nreg + 1, np.float32)
        ww = np.ones(nreg + 1, np.float32)
        for j, box in enumerate(ndimage.find_objects(reg), start=1):
            if box is not None:
                hh[j] = box[0].stop - box[0].start
                ww[j] = box[1].stop - box[1].start
        cnt = np.bincount(reg.ravel() * 256 + P.ravel(), minlength=(nreg + 1) * 256).reshape(nreg + 1, 256)
        dm_sum = np.bincount(reg.ravel(), weights=S.ravel(), minlength=nreg + 1)
        L = reg[gr, gc]
        a = np.maximum(area[L], 1.0)
        a[L == 0] = 1.0
        out["area"][sl] = a
        out["log_area"][sl] = np.log1p(a)
        hw = np.where(L > 0, hh[L] * ww[L], 1.0)
        out["bbox_fill"][sl] = a / np.maximum(hw, 1.0)
        out["aspect"][sl] = np.where(L > 0, np.maximum(hh[L], ww[L]) /
                                     np.maximum(np.minimum(hh[L], ww[L]), 1.0), 1.0)
        out["purity"][sl] = np.where(L > 0, cnt[L].max(1) / a, 1.0)
        out["n_pred_classes"][sl] = np.where(L > 0, (cnt[L] > 0).sum(1), 1)
        out["region_disagree_mean"][sl] = np.where(L > 0, dm_sum[L] / a, S[gr, gc])

        # relation to the labeled cells
        fg = (cur > 0) & (cur != masks.IGNORE)
        if fg.any():
            d_bg, ind = ndimage.distance_transform_edt(~fg, return_indices=True)
            d_fg = ndimage.distance_transform_edt(fg)
            cc, _ = ndimage.label(fg, structure=eight)
            carea = np.bincount(cc.ravel()).astype(np.float32)
            carea[0] = 0
            inside = fg[gr, gc]
            out["dist_label_edge"][sl] = np.where(inside, d_fg[gr, gc], d_bg[gr, gc])
            near = cc[ind[0][gr, gc], ind[1][gr, gc]]
            out["touching_cell_area"][sl] = np.where(inside, carea[cc[gr, gc]], carea[near])
        else:
            out["dist_label_edge"][sl] = float(max(h, w))
            out["touching_cell_area"][sl] = 0.0

        # neighbourhood
        dens = ndimage.uniform_filter(E.astype(np.float32), 5, mode="constant")
        sm = ndimage.uniform_filter(S, 5, mode="constant")
        out["local_flag_density"][sl] = dens[gr, gc]
        out["local_disagree_mean"][sl] = sm[gr, gc] / np.maximum(dens[gr, gc], 1e-6)
        Pp = np.pad(P, 1, mode="edge")
        agree = np.zeros((h, w), np.float32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    agree += Pp[1 + dr:1 + dr + h, 1 + dc:1 + dc + w] == P
        out["neighbor_pred_agreement"][sl] = agree[gr, gc] / 8.0

    for name, col in out.items():
        if not np.isfinite(col).all():
            raise ValueError(f"{name}: {int((~np.isfinite(col)).sum())} non-finite values")
    return Pool(idx=pidx, label=lab[rows], is_cal=is_cal, features=out, direction=direction)


def _deciles(x):
    return [float(v) for v in np.percentile(np.asarray(x, float), [0, 10, 25, 50, 75, 90, 100])]


def summarize_pool(pool: Pool, pstar: float, round_k: int, variant: str = "") -> dict:
    """The statistics the LLM proposer sees (no labels, no images, no scores): quantiles of
    every feature over a uniform sample of the pool, the predicted-class shares and the Spearman
    correlations between the 13 signals."""
    n = len(pool)
    rng = np.random.default_rng(SUMMARY_SEED)
    s = rng.choice(n, size=min(SUMMARY_SAMPLE, n), replace=False)
    f = pool.features
    sig = list(SIGNALS)
    M = np.column_stack([rank(f[k][s]) for k in sig])
    M = M - M.mean(0)
    sd = np.where(M.std(0) > 0, M.std(0), 1.0)
    R = (M.T @ M) / len(M) / np.outer(sd, sd)
    pc = f["pred_class"][s].astype(int)
    return {"variant": variant, "direction": pool.direction, "pstar": pstar, "round": round_k,
            "n_pool": int(n), "n_sampled": int(len(s)),
            "deciles": {k: _deciles(f[k][s]) for k in FEATURES if k != "pred_class"},
            "pred_class_share": {str(c): float((pc == c).mean()) for c in np.unique(pc)},
            "signal_corr": {"names": sig, "matrix": np.round(R, 3).tolist()},
            "definitions": CONTEXT_FEATURES}
