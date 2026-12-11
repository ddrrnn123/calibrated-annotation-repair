#!/usr/bin/env python3
"""Rebuild the paper's rounds figure from results/chains.json: label Dice on the 641 non-calibration
training patches (top) and model Dice on the clean test set (bottom) over correction rounds 0
(noisy labels) to 10, for both of our chains and the volume-matched random-pixel chain. Single-signal
correction is a reference line in the model row; rings mark each of our chains' stopping round.

    python scripts/make_figures.py [--out outputs/figures/fig_rounds_label_model.pdf] [--png PATH]

Needs matplotlib.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                           # noqa: E402
from matplotlib.legend_handler import HandlerTuple        # noqa: E402
from matplotlib.ticker import MaxNLocator                 # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = ("lizard_shrinkage", "lizard_missing", "lizard_affine", "lizard_expansion",
            "lizard_edgenoise_mix", "lizard_adding")
SERIES = [("llm", "LLM proposer (Ours)", "#257de0", "-", "o"),
          ("blind", "Blind-search proposer (Ours)", "#00b894", "-.", "^"),
          ("random", "Random pixels", "#f47230", "--", "s")]
INK, INK2 = "#191919", "#666666"
W_IN = 6.0
FS_TICK, FS_LABEL, FS_TITLE, FS_LEG = 7.5, 8, 8.5, 7.5
ROWS = (("label_dice", "Label\nDice (%)"), ("model_dice", "Model\nDice (%)"))


def build(chains, figsize, square):
    fig, axes = plt.subplots(2, 6, figsize=figsize, sharex=True, squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.03, hspace=0.04)
    for j, v in enumerate(VARIANTS):
        d = chains[v]
        for i, (field, ylab) in enumerate(ROWS):
            ax = axes[i, j]
            if field == "model_dice":
                ax.axhline(100 * d["single_signal_model_dice"], color=INK2, lw=0.9, ls=(0, (6, 2)), zorder=1)
            for kind, _, col, ls, mk in SERIES:
                ys = [100 * r[field] for r in d["chains"][kind]]
                ax.plot(range(0, 11), ys, color=col, ls=ls, lw=1.3, marker=mk, ms=2.6,
                        markeredgewidth=0, zorder=3 if kind == "llm" else 2)
            for kind, _, col, _, _ in SERIES:
                if kind in d["stop_round"]:
                    k = d["stop_round"][kind]
                    ax.plot([k], [100 * d["chains"][kind][k][field]], marker="o", ms=6.5, mfc="none", mec=col,
                            mew=1.1, ls="none", zorder=4, clip_on=False)
            ax.margins(y=0.08)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5)
            ax.set_xticks([0, 5, 10])
            ax.set_xlim(-0.5, 10.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.tick_params(labelsize=FS_TICK, length=2.5, pad=1.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(d["name"], fontsize=FS_TITLE, color=INK, pad=3)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=FS_LABEL, labelpad=2)
    handles = [plt.Line2D([], [], color=c, ls=ls, marker=mk, ms=3.5, lw=1.3) for _, _, c, ls, mk in SERIES]
    labels = [lab for _, lab, *_ in SERIES]
    rings = tuple(plt.Line2D([], [], color=col, ls="none", marker="o", ms=6, mfc="none", mew=1.1)
                  for kind, _, col, _, _ in SERIES if kind in ("llm", "blind"))
    handles += [plt.Line2D([], [], color=INK2, ls=(0, (6, 2)), lw=0.9), rings]
    labels += ["Single-signal, one round", "Stopping round"]
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=FS_LEG,
               handlelength=2.0, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.1,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})
    fig.supxlabel("Correction round (0 = noisy labels)", fontsize=FS_LABEL, color=INK)
    if square:
        for ax in axes.flat:
            ax.set_box_aspect(1)
    return fig, axes


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "figures", "fig_rounds_label_model.pdf"))
    ap.add_argument("--png", help="also write a PNG preview here")
    args = ap.parse_args()
    with open(os.path.join(ROOT, "results", "chains.json")) as f:
        chains = json.load(f)["variants"]
    # draw once to measure, then shrink the height so every panel is square
    w, h0 = W_IN, 3.2
    fig, axes = build(chains, (w, h0), square=False)
    fig.canvas.draw()
    pos = axes[0, 0].get_position()
    excess = pos.height * h0 - pos.width * w
    plt.close(fig)
    fig, _ = build(chains, (w, h0 - 2 * excess), square=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    if args.png:
        fig.savefig(args.png, bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
