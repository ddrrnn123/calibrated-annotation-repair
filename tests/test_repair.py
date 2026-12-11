"""Unit tests on small synthetic data. Run with `pytest -q`."""
from __future__ import annotations

import os

import numpy as np
import pytest

from annotation_repair import masks, metrics, stopping
from annotation_repair.calibration import calibration_split, parent_of
from annotation_repair.formula import FormulaError, evaluate, rank
from annotation_repair.loop import repair_round
from annotation_repair.proposers import (PROMPT_SHA256, BlindSearch, RuleLibrary, random_formula,
                                         render_prompt)
from annotation_repair.selection import precision_at

EPOCHS = list(range(10, 101, 10))


# ---- formulas ---------------------------------------------------------------------------------
def test_formula_accepts_the_grammar():
    f = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([0.5, 0.1, 0.9])}
    for e in ("a", "-a", "rank(a) * b", "where(a > 1, b, 0)", "clip(a - b, 0, 2) ** 2",
              "log1p(a) + sqrt(b) + abs(-a) + zscore(b)", "minimum(a, b) / maximum(a, 1)"):
        assert evaluate(e, f).shape == (3,)


@pytest.mark.parametrize("e", ["__import__('os')", "a.sum()", "a[0]", "[x for x in a]", "lambda x: x",
                               "open('f')", "unknown_feature", "'text'", "a if a else b", "a / (a - a)"])
def test_formula_refuses_everything_else(e):
    with pytest.raises(FormulaError):
        evaluate(e, {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])})


def test_rank_is_tie_aware():
    r = rank(np.array([5.0, 1.0, 3.0, 3.0, 9.0]))
    assert r.min() == 0 and r.max() == 1 and r[2] == r[3]
    assert np.allclose(rank(np.full(4, 2.0)), 0.5)


def test_precision_at_breaks_ties_to_the_lower_row():
    score = np.array([1.0, 1.0, 1.0, 0.0] * 5)
    correct = np.array([True, False, False, False] * 5)
    p, k = precision_at(score, correct, 0.10)
    assert k == 2 and p == 0.5          # rows 0 and 1


# ---- break-even precision ---------------------------------------------------------------------
@pytest.mark.parametrize("direction", ["bg2c", "c2bg"])
def test_break_even_is_exact_for_binary_foreground_dice(direction):
    rng = np.random.default_rng(0)
    for _ in range(200):
        tp, fp, fn = rng.integers(1, 10_000, 3)
        n = int(rng.integers(1, 5_000))
        d0 = 2 * tp / (2 * tp + fp + fn)
        pstar = stopping.break_even_precision(d0, direction)
        p = float(rng.random())
        good = int(round(p * n))
        if direction == "bg2c":      # correct: FN -> TP; wrong: adds FP
            d1 = 2 * (tp + good) / (2 * (tp + good) + (fp + n - good) + (fn - good))
        else:                        # correct: removes FP; wrong: TP -> FN
            if good > fp or n - good > tp:
                continue
            d1 = 2 * (tp - (n - good)) / (2 * (tp - (n - good)) + (fp - good) + (fn + n - good))
        if abs(good / n - pstar) > 1e-9:
            assert (d1 > d0) == (good / n > pstar)


def test_stop_round():
    assert stopping.stop_round([0.1, 0.9, 0.9], 0.5) == 3      # round 1 always runs
    assert stopping.stop_round([0.9, 0.9, 0.4, 0.9], 0.5) == 2
    assert not stopping.should_stop(1, 0.0, 0.5) and stopping.should_stop(2, 0.4, 0.5)


# ---- calibration split, proposers -------------------------------------------------------------
def test_calibration_split_keeps_parents_whole():
    parents = {i: f"img_{i % 7}" for i in range(1, 71)} | {100 + i: "big" for i in range(30)}
    s = calibration_split(parents, 0.2)
    cal, rest = set(s["calibration"]["parents"]), set(s["train"]["parents"])
    assert not cal & rest and len(s["calibration"]["image_ids"]) <= 0.2 * len(parents)
    assert parent_of("dpath_60__y580_x891") == "dpath_60"


def test_proposers():
    assert len(RuleLibrary().candidates({}, 1)) == 54
    draws = [c["expression"] for c in BlindSearch().candidates({}, 1)]
    assert len(draws) == 120 and draws == [c["expression"] for c in BlindSearch().candidates({}, 1)]
    assert draws != [c["expression"] for c in BlindSearch().candidates({}, 2)]   # fresh draw per round
    assert random_formula(np.random.default_rng(0), ["a", "b"])
    assert PROMPT_SHA256 == "267c8d8c6d95bb2bf1cd1fcd30f6ef5fb09e841fd28c7bc35951ee456cbdbd87"


# ---- one synthetic round end to end -----------------------------------------------------------
def _make_round(tmp, direction):
    """Two images; image 1 is a calibration patch. Clean labels hold four 6x6 cells per image;
    the noisy labels drop half of them (bg2c) or add four spurious ones (c2bg). The 'model'
    predicts the clean cells, so the right edits are the dropped/spurious cells."""
    clean_dir, noisy_dir, shard_dir = (os.path.join(tmp, x) for x in ("clean", "noisy", "shards"))
    rng = np.random.default_rng(1)
    ids, records = [1, 2], {e: [] for e in EPOCHS}
    for iid in ids:
        clean = np.zeros((512, 512), np.uint8)
        cells = [(40 + 60 * j, 50, 1 + j % 2) for j in range(4)]
        for r, c, cls in cells:
            clean[r:r + 6, c:c + 6] = cls
        noisy = clean.copy()
        if direction == "bg2c":
            for r, c, _ in cells[:2]:
                noisy[r:r + 6, c:c + 6] = 0
        else:
            for j in range(4):
                noisy[300 + 30 * j:306 + 30 * j, 300:306] = 1
        masks.write_mask(clean_dir, iid, clean)
        masks.write_mask(noisy_dir, iid, noisy)
        wrong_r, wrong_c = np.nonzero(clean != noisy)
        unsure_r, unsure_c = np.nonzero((noisy > 0) & (clean == noisy))
        for e in EPOCHS:
            rr = np.concatenate([wrong_r, unsure_r[:20]])
            cc = np.concatenate([wrong_c, unsure_c[:20]])
            lab = noisy[rr, cc]
            pred = np.where(np.arange(len(rr)) < len(wrong_r), clean[rr, cc], lab)
            records[e].append((masks.pixel_ids(iid, rr, cc), lab, pred,
                               rng.integers(10, 200, len(rr)).astype(np.uint8),
                               rng.integers(150, 255, len(rr)).astype(np.uint8)))
    os.makedirs(shard_dir)
    for e, recs in records.items():
        cols = [np.concatenate(x) for x in zip(*recs)]
        o = np.argsort(cols[0])
        np.savez(os.path.join(shard_dir, f"epoch_{e:03d}.npz"), idx=cols[0][o], label=cols[1][o],
                 pred=cols[2][o], p_label=cols[3][o], p_pred=cols[4][o])
    return clean_dir, noisy_dir, shard_dir


@pytest.mark.parametrize("direction", ["bg2c", "c2bg"])
def test_synthetic_round(tmp_path, direction):
    clean_dir, noisy_dir, shard_dir = _make_round(str(tmp_path), direction)
    out = os.path.join(str(tmp_path), "next")
    rec = repair_round(round_k=1, shard_dir=shard_dir, labels_in=noisy_dir, labels_out=out,
                       clean_dir=clean_dir, calibration_ids=[1], direction=direction, pstar=0.3,
                       proposer=RuleLibrary())
    assert not rec["stopped"] and rec["edits"]["n_edits"] == round(0.1 * rec["n_pool"])
    assert masks.image_ids(out) == [1, 2]
    lq = metrics.label_quality(clean_dir, noisy_dir, out, [1, 2])
    assert lq["edits"]["n_edits"] > 0
    assert render_prompt(rec["pool_summary"]).startswith("You are designing a ranking function")
    # round 2 with the same pool stops when calibration precision falls below p*
    rec2 = repair_round(round_k=2, shard_dir=shard_dir, labels_in=noisy_dir,
                        labels_out=os.path.join(str(tmp_path), "never"), clean_dir=clean_dir,
                        calibration_ids=[1], direction=direction, pstar=1.01, proposer=RuleLibrary())
    assert rec2["stopped"] and not os.path.exists(os.path.join(str(tmp_path), "never"))
