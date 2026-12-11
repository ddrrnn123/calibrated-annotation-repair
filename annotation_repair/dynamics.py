"""Reading the training-dynamics log.

During training, the probe writes one sparse file per checkpoint (`epoch_010.npz`, ...,
`epoch_100.npz`) holding only the pixels that are not confidently correct at that checkpoint,
meaning the probability of the labeled class is below 0.9 or the predicted class differs from
the label. Each file has five aligned arrays, sorted by pixel id:

    idx      int64  pixel id (see masks.py)
    label    uint8  the training label of the pixel
    pred     uint8  predicted class
    p_label  uint8  probability of the labeled class, quantized to 0..255
    p_pred   uint8  probability of the predicted class, quantized to 0..255

A pixel missing from a checkpoint was confidently correct there, so it is filled in with its
known values (predicted class = label, label probability = 0.9) and never with zero.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np

P_LABEL_THRESHOLD = 0.9
ABSENT_P_LABEL_FILL = np.uint8(round(255 * P_LABEL_THRESHOLD))
FIELDS = ("idx", "label", "pred", "p_label", "p_pred")


def available_epochs(shard_dir: str) -> list[int]:
    out = []
    for p in glob.glob(os.path.join(shard_dir, "epoch_*.npz")):
        m = re.search(r"epoch_(\d+)\.npz$", p)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def load_epoch(shard_dir: str, epoch: int) -> dict[str, np.ndarray]:
    with np.load(os.path.join(shard_dir, f"epoch_{epoch:03d}.npz")) as z:
        d = {k: z[k] for k in FIELDS}
    if not np.all(np.diff(d["idx"]) > 0):
        order = np.argsort(d["idx"], kind="stable")
        d = {k: v[order] for k, v in d.items()}
    return d


def load_trajectories(shard_dir: str) -> dict:
    """Per-pixel trajectories over all checkpoints, on the rows of the last checkpoint.

    Returns idx, label (N,) and present, p_label, p_pred, pred (E, N), plus the epochs. The last
    checkpoint defines the candidates, which is what the finished model flags as worth a look.
    """
    epochs = available_epochs(shard_dir)
    if not epochs:
        raise FileNotFoundError(f"no checkpoint logs under {shard_dir}")
    ref = load_epoch(shard_dir, epochs[-1])
    idx, label = ref["idx"], ref["label"]
    n, e = len(idx), len(epochs)
    present = np.zeros((e, n), dtype=bool)
    p_label = np.full((e, n), ABSENT_P_LABEL_FILL, dtype=np.uint8)
    p_pred = np.zeros((e, n), dtype=np.uint8)
    pred = np.tile(label, (e, 1))
    for i, ep in enumerate(epochs):
        d = ref if ep == epochs[-1] else load_epoch(shard_dir, ep)
        pos = np.clip(np.searchsorted(d["idx"], idx), 0, len(d["idx"]) - 1)
        hit = d["idx"][pos] == idx
        src = pos[hit]
        present[i, hit] = True
        p_label[i, hit] = d["p_label"][src]
        p_pred[i, hit] = d["p_pred"][src]
        pred[i, hit] = d["pred"][src]
        p_pred[i, ~hit] = p_label[i, ~hit]      # absent: pred == label, so p_pred == p_label
        if not np.array_equal(d["label"][src], label[hit]):
            raise RuntimeError(f"labels differ between epoch {ep} and epoch {epochs[-1]}: "
                               f"the logs come from different label sets")
    return {"idx": idx, "label": label, "epochs": np.asarray(epochs), "present": present,
            "p_label": p_label, "p_pred": p_pred, "pred": pred}
