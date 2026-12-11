"""One correction round, and a chain of rounds (paper, Algorithm 1).

repair_round needs the training-dynamics log of a model trained on the current labels. run_chain
alternates training and repair; it takes the training step as a function, since training is
done by the separate nnU-Net setup.
"""
from __future__ import annotations

import os

import numpy as np

from . import masks
from .dynamics import load_trajectories
from .editing import apply_edits
from .features import build_pool, summarize_pool
from .selection import correct_edits, select_formula
from .signals import compute_signals
from .stopping import should_stop


def repair_round(*, round_k: int, shard_dir: str, labels_in: str, labels_out: str,
                 clean_dir: str, calibration_ids, direction: str, pstar: float, proposer,
                 variant: str = "", rank_precision: str = "float64") -> dict:
    """Build the pool, select a formula on calibration and, unless the stopping rule fires,
    write labels_out with the top 10% of the pool edited.

    shard_dir        checkpoint logs of the model trained on labels_in
    clean_dir        clean labels; only the calibration patches are read
    proposer         an object with .candidates(summary, round_k) and .n_valid (proposers.py)
    rank_precision   arithmetic of the rank combinations (signals.compute_signals); the paper's
                     round 1 used "float32", every later round "float64"
    """
    traj = load_trajectories(shard_dir)
    pool = build_pool(traj, compute_signals(traj, rank_precision=rank_precision), labels_in,
                      direction, calibration_ids)
    del traj
    summary = summarize_pool(pool, pstar, round_k, variant)
    correct_cal = correct_edits(pool, clean_dir, np.nonzero(pool.is_cal)[0])
    sel = select_formula(proposer.candidates(summary, round_k), pool, correct_cal, proposer.n_valid)
    c_k = sel["selected"]["cal_precision"]
    out = {"round": round_k, "direction": direction, "pstar": pstar, "n_pool": sel["n_pool"],
           "n_cal": sel["n_cal"], "selected_formula": sel["selected"]["expression"],
           "calibration_precision": c_k, "n_candidates": len(sel["scored"]),
           "n_invalid": len(sel["invalid"]), "candidates": sel["scored"], "invalid": sel["invalid"],
           "pool_summary": summary}
    if should_stop(round_k, c_k, pstar):
        out["stopped"] = True
        return out
    out["stopped"] = False
    out["edits"] = apply_edits(pool, sel["selected"]["expression"], labels_in, labels_out)
    return out


def run_chain(*, train_fn, work_dir: str, noisy_dir: str, clean_dir: str, calibration_ids,
              direction: str, pstar: float, proposer, max_rounds: int = 10, variant: str = "") -> dict:
    """Alternate training and repair from the noisy labels until the stopping rule fires.

    train_fn(labels_dir, shard_dir) trains a model from scratch on labels_dir and writes its
    checkpoint logs into shard_dir. Returns the per-round records and the final label directory,
    whose model is the one trained on it in the following round.
    """
    rounds, labels = [], noisy_dir
    for k in range(1, max_rounds + 1):
        shards = os.path.join(work_dir, f"dynamics_r{k - 1}")
        train_fn(labels, shards)
        nxt = os.path.join(work_dir, f"labels_r{k}")
        rec = repair_round(round_k=k, shard_dir=shards, labels_in=labels, labels_out=nxt,
                           clean_dir=clean_dir, calibration_ids=calibration_ids,
                           direction=direction, pstar=pstar, proposer=proposer, variant=variant)
        rounds.append(rec)
        if rec["stopped"]:
            return {"rounds": rounds, "stop_round": k - 1, "labels": labels}
        labels = nxt
    train_fn(labels, os.path.join(work_dir, f"dynamics_r{max_rounds}"))
    return {"rounds": rounds, "stop_round": max_rounds, "labels": labels,
            "n_images": len(masks.image_ids(labels))}
