"""Editing the labels (paper, Section 2.3).

The selected formula ranks the whole pool and its top 10% are edited in the round's direction:
a background-to-cell edit paints the pixel with its predicted class, a cell-to-background edit
erases it. No edit changes the class of a labeled cell, and because the direction is fixed, an
edited pixel cannot re-enter the pool.
"""
from __future__ import annotations

import collections
import shutil

import numpy as np

from . import masks
from .features import FEATURES, Pool
from .formula import evaluate
from .selection import TOP_FRACTION, edit_targets


def apply_edits(pool: Pool, formula: str, labels_in: str, labels_out: str,
                frac: float = TOP_FRACTION) -> dict:
    """Write labels_out = labels_in with the top `frac` of the pool edited.

    The ranking uses the formula's values in float32 and a stable sort, so ties go to the lower
    pixel id. This matches the runs reported in the paper exactly.
    """
    score = evaluate(formula, pool.features, FEATURES).astype(np.float32)
    budget = int(round(frac * len(pool)))
    order = np.argsort(-score, kind="stable")[:budget]
    target = edit_targets(pool)
    shutil.copytree(labels_in, labels_out)
    img = masks.image_of(pool.idx[order])
    by_image = collections.defaultdict(list)
    for j, iid in zip(order, img):
        by_image[int(iid)].append(j)
    counts = collections.Counter()
    for iid, rows in sorted(by_image.items()):
        mask = masks.read_mask(labels_in, iid)
        rows = np.asarray(rows)
        r, c = masks.row_col(pool.idx[rows])
        cur = mask[r, c]
        if np.any((cur != masks.IGNORE) & (cur != pool.label[rows])):
            raise RuntimeError(f"image {iid}: labels_in differ from the labels the model was "
                               f"trained on; the pool was built from another label set")
        keep = cur != masks.IGNORE
        mask[r[keep], c[keep]] = target[rows][keep]
        counts["edited"] += int(keep.sum())
        counts["skipped_ignore"] += int((~keep).sum())
        masks.write_mask(labels_out, iid, mask)
    return {"n_pool": int(len(pool)), "n_edits": int(budget), "images_changed": len(by_image),
            **dict(counts)}
