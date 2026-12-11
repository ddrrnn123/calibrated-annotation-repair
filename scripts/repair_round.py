#!/usr/bin/env python3
"""Run one correction round.

    python scripts/repair_round.py --round 2 --direction bg2c --pstar 0.3407 \
        --shards runs/affine/dynamics_r1 --labels-in runs/affine/labels_r1 \
        --labels-out runs/affine/labels_r2 --clean data/lizard/clean \
        --calibration data/lizard/calibration_split.json --proposer blind \
        --record runs/affine/round_2.json

--shards holds the checkpoint logs (epoch_010.npz ... epoch_100.npz) of the model trained on
--labels-in. --proposer is `llm` (needs --llm-model and vLLM), `blind`, `library`, or a path
pattern with {round} pointing at stored proposals, e.g.
results/llm_proposals/lizard_affine_r{round}.json. If the stopping rule fires, --labels-out is
not written and the record says so.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from annotation_repair.loop import repair_round                    # noqa: E402
from annotation_repair.proposers import BlindSearch, LLMProposer, RuleLibrary, StoredProposals  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="one calibrated annotation-repair round")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--direction", choices=("bg2c", "c2bg"), required=True)
    ap.add_argument("--pstar", type=float, required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--labels-in", required=True)
    ap.add_argument("--labels-out", required=True)
    ap.add_argument("--clean", required=True, help="clean label masks (only calibration patches are read)")
    ap.add_argument("--calibration", required=True, help="JSON with calibration.image_ids")
    ap.add_argument("--proposer", default="blind")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--record", default=None)
    ap.add_argument("--rank-precision", choices=("float64", "float32"), default="float64",
                    help="arithmetic of the rank-combination signals; the paper's round 1 used float32")
    a = ap.parse_args()
    if a.proposer == "llm":
        prop = LLMProposer(a.llm_model)
    elif a.proposer == "blind":
        prop = BlindSearch()
    elif a.proposer == "library":
        prop = RuleLibrary()
    else:
        prop = StoredProposals(lambda k: a.proposer.format(round=k))
    cal = json.load(open(a.calibration))["calibration"]["image_ids"]
    rec = repair_round(round_k=a.round, shard_dir=a.shards, labels_in=a.labels_in,
                       labels_out=a.labels_out, clean_dir=a.clean, calibration_ids=cal,
                       direction=a.direction, pstar=a.pstar, proposer=prop,
                       rank_precision=a.rank_precision)
    print(f"round {a.round}: pool {rec['n_pool']:,}, selected {rec['selected_formula']!r}, "
          f"calibration precision {rec['calibration_precision']:.4f} (p* {a.pstar}), "
          f"{'STOPPED' if rec['stopped'] else str(rec['edits']['n_edits']) + ' edits'}")
    if a.record:
        with open(a.record, "w") as f:
            json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
