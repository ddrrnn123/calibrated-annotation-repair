#!/usr/bin/env python3
"""Rebuild the paper's tables from the result files in results/. Standard library only.

    python scripts/make_tables.py [--out outputs/tables]

Writes one LaTeX tabular per table (the paper wraps each in its float):
  baselines.tex       Table 1    model Dice of ours and the published noisy-label methods
  label_quality.tex   Table 2    label Dice and cumulative edit precision at the stopping round
  settings.tex        Table 4    edit direction, p* and stopping round K per noise variant
  ablation.tex        Table 5    model Dice of the ablation chains at rounds 1 and 10 and at K
  proposers.tex       Table 6    fixed-pool replay of selection with different proposers
  policy_replay.tex   Table 7    fixed-pool replay of re-selected and frozen policies

Values print as 100 x the stored fraction. \\rankfirst / \\ranksecond mark the best and second-best
displayed value (ties share a mark); the paper defines them as red and blue.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from statistics import mean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
VARIANTS = ("lizard_shrinkage", "lizard_missing", "lizard_affine", "lizard_expansion",
            "lizard_edgenoise_mix", "lizard_adding")
HEADER = ("Noise variant", "Shrinkage", "Missing", "Affine", "Expansion", "Edge noise", "Adding")
SIGNALS = ("final_disagree", "disagree_mean", "disagree_max", "disagree_early", "disagree_late",
           "memorization", "frac_disagree", "pred_persistence", "combo_early_max_mem",
           "combo_early_max", "combo_mean_persist", "combo_early_persist", "combo_late_persist")


def load(rel):
    with open(os.path.join(RESULTS, rel)) as f:
        return json.load(f)


CHAINS = load("chains.json")["variants"]


def replay(v, k):
    return load(f"replay/{v}_r{k}.json")


# ---- formatting ------------------------------------------------------------------------------
def marked(vals, nd):
    """Format 100 x value with nd decimals; mark the top two displayed values."""
    shown = [round(100 * x, nd) for x in vals]
    top = sorted(set(shown), reverse=True)
    out = []
    for s in shown:
        t = f"{s:.{nd}f}"
        if s == top[0]:
            t = f"\\rankfirst{{{t}}}"
        elif len(top) > 1 and s == top[1]:
            t = f"\\ranksecond{{{t}}}"
        out.append(t)
    return out


def tabular(spec, head, rows):
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *head, "\\midrule", *rows,
                      "\\bottomrule", "\\end{tabular}"]) + "\n"


def row(label, cells):
    return f"{label} & " + " & ".join(cells) + " \\\\"


# ---- selection over a candidate list -----------------------------------------------------------
def valid(rows):
    return [r for r in rows if r.get("valid", True) and r.get("cal_precision") is not None]


def pick(rows):
    """Calibration argmax; ties go to the first candidate proposed."""
    return max(valid(rows), key=lambda r: r["cal_precision"])


def expected_best(rows, k):
    """Expected non-calibration precision of the calibration argmax over all k-subsets of rows."""
    rows = valid(rows)
    n = len(rows)
    order = sorted(range(n), key=lambda i: (-rows[i]["cal_precision"], i))
    total = math.comb(n, k)
    return sum(rows[i]["app_precision"] * math.comb(n - 1 - r, k - 1) / total
               for r, i in enumerate(order) if n - 1 - r >= k - 1)


# ---- tables ------------------------------------------------------------------------------------
def baselines():
    b = load("baselines.json")["methods"]
    named = [("No correction", b["noisy"]), ("+ clean calibration labels", b["cleancal"]),
             ("Relabel to prediction", b["flip"]),
             ("Soft bootstrapping~\\citep{reed2015bootstrapping}", b["bootsoft"]),
             ("GCE~\\citep{zhang2018gce}", b["gce"]),
             ("SELFIE-style~\\citep{song2019selfie}", b["selfie"]),
             ("NCE+NMAE~\\citep{ma2020normalized}", b["ncenmae"]),
             ("NR-Dice~\\citep{wang2020coplenet}", b["nrdice"]),
             ("Confident learning~\\citep{northcutt2021confident}", b["cl"]),
             ("ADELE~\\citep{liu2022adele}", b["adele"]),
             ("CASC-AI~\\citep{deng2025casc}", b["casc"]),
             ("LLM proposer (Ours)", {v: model_at(v, "llm", "llm") for v in VARIANTS}),
             ("Blind-search proposer (Ours)", {v: model_at(v, "blind", "blind") for v in VARIANTS})]
    vals = [[sc[v] for v in VARIANTS] for _, sc in named]
    vals = [r + [mean(r)] for r in vals]
    cols = [marked([r[c] for r in vals], 2) for c in range(len(VARIANTS) + 1)]
    rows = []
    for i, (label, _) in enumerate(named):
        if label.startswith("Soft bootstrapping") or label == "LLM proposer (Ours)":
            rows.append("\\midrule")
        rows.append(row(label, [cols[c][i] for c in range(len(VARIANTS) + 1)]))
    return tabular("lccccccc", [row("Method", list(HEADER[1:]) + ["Mean"])], rows)


def at(v, chain, k):
    return CHAINS[v]["chains"][chain][k]


def model_at(v, chain, stop_of):
    return at(v, chain, CHAINS[v]["stop_round"][stop_of])["model_dice"]


def label_quality():
    rows, cols = [], [[] for _ in range(7)]
    for v in VARIANTS:
        K, Kb = CHAINS[v]["stop_round"]["llm"], CHAINS[v]["stop_round"]["blind"]
        lab = [at(v, "llm", 0)["label_dice"], at(v, "random", K)["label_dice"],
               at(v, "llm", K)["label_dice"], at(v, "blind", Kb)["label_dice"]]
        prec = [at(v, "random", K)["edit_precision_cumulative"], at(v, "llm", K)["edit_precision_cumulative"],
                at(v, "blind", Kb)["edit_precision_cumulative"]]
        for c, x in zip(cols, lab + prec):
            c.append(x)
        rows.append(row(CHAINS[v]["name"], marked(lab, 2) + marked(prec, 1)))
    m = [mean(c) for c in cols]
    rows += ["\\midrule", row("Mean", marked(m[:4], 2) + marked(m[4:], 1))]
    head = [" & \\multicolumn{4}{c|}{Label Dice} & \\multicolumn{3}{c}{Edit precision} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
            row("Noise variant", ["Noisy", "Random", "LLM$^*$", "Blind search$^*$",
                                  "Random", "LLM$^*$", "Blind search$^*$"])]
    return tabular("lcccc|ccc", head, rows)


def settings():
    name = {"bg2c": "background $\\rightarrow$ cell", "c2bg": "cell $\\rightarrow$ background"}
    rows = [row(CHAINS[v]["name"], [name[CHAINS[v]["direction"]], f"{100 * CHAINS[v]['pstar']:.1f}",
                                    str(CHAINS[v]["stop_round"]["llm"]), str(CHAINS[v]["stop_round"]["blind"])])
            for v in VARIANTS]
    head = [" & & & \\multicolumn{2}{c}{Stopping round $K$} \\\\", "\\cmidrule(lr){4-5}",
            row("Noise variant", ["Edit direction", "$p^*$ (\\%)", "LLM", "Blind search"])]
    return tabular("llccc", head, rows)


def ablation():
    f2 = lambda x: f"{100 * x:.2f}"  # noqa: E731
    rows, cols = [], [[] for _ in range(7)]
    for v in VARIANTS:
        K = CHAINS[v]["stop_round"]["llm"]
        r10 = [at(v, c, 10)["model_dice"] for c in ("random", "blind", "llm")]
        vals = [at(v, "llm", 0)["model_dice"], CHAINS[v]["single_signal_model_dice"],
                at(v, "llm", 1)["model_dice"]] + r10 + [at(v, "llm", K)["model_dice"]]
        for c, x in zip(cols, vals):
            c.append(x)
        rows.append(row(CHAINS[v]["name"], [f2(x) for x in vals[:3]] + marked(r10, 2) + [f"{f2(vals[6])} ({K})"]))
    m = [mean(c) for c in cols]
    rows.append("\\midrule\n" + row("Mean", [f2(x) for x in m[:3]] + marked(m[3:6], 2) + [f2(m[6])]))
    head = [" & & \\multicolumn{2}{c}{Round 1} & \\multicolumn{3}{c}{Round 10} & \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}",
            row("Noise variant", ["No correction", "Single-signal", "LLM$^*$", "Random", "Blind search$^*$",
                                  "LLM$^*$", "LLM$^*$ at $K$"])]
    return tabular("lc@{\\hspace{8pt}}cc@{\\hspace{8pt}}ccc@{\\hspace{8pt}}c", head, rows)


def proposers():
    def per_round(d):
        blind = [pick(d["blind42"])["app_precision"]] + [pick(x["candidates"])["app_precision"] for x in d["blind"]]
        return {"llm": pick(d["llm"])["app_precision"], "s54": pick(d["s54"])["app_precision"],
                "s54_24": expected_best(d["s54"], 24),
                "h13": pick([r for r in d["s54"] if r["rule"] in SIGNALS])["app_precision"],
                "blind": mean(blind)}
    per = {v: [per_round(replay(v, k)) for k in range(1, 11)] for v in VARIANTS}
    names = [("llm", "LLM, 24 proposals"), ("s54", "Rule library (54)"), ("s54_24", "Rule library (24 random)"),
             ("h13", "Dynamics signals (13)"), ("blind", "Blind search (24)")]
    vals = []
    for key, _ in names:
        r = [mean(x[key] for x in per[v]) for v in VARIANTS]
        vals.append(r + [mean(r)])
    cols = [marked([r[c] for r in vals], 1) for c in range(len(VARIANTS) + 1)]
    rows = [row(label, [cols[c][i] for c in range(len(VARIANTS) + 1)]) for i, (_, label) in enumerate(names)]
    return tabular("lccccccc", [row("Proposer", list(HEADER[1:]) + ["Mean"])], rows)


def policy_replay():
    names = [("llm_adaptive", "LLM, re-selected"), ("library_adaptive", "Library, re-selected"),
             ("llm_round1_fixed", "LLM round-1 formula, fixed"),
             ("library_round1_fixed", "Library round-1 rule, fixed"),
             ("final_disagree_fixed", "\\texttt{final\\_disagree}, fixed")]
    per = {}
    for v in VARIANTS:
        acc = {n: [] for n, _ in names}
        lib1 = None
        for k in range(1, 11):
            d = replay(v, k)
            lib_rows = [r for r in d["s54"] if r["valid"]]
            lib = max(lib_rows, key=lambda r: r["cal_precision"])
            if k == 1:
                lib1 = lib["rule"]
            by_rule = {r["rule"]: r for r in lib_rows}
            acc["llm_adaptive"].append(max((r for r in d["llm"] if r["valid"]),
                                           key=lambda r: r["cal_precision"])["app_precision"])
            acc["library_adaptive"].append(lib["app_precision"])
            acc["llm_round1_fixed"].append(d["frozen"]["app_precision"])
            acc["library_round1_fixed"].append(by_rule[lib1]["app_precision"] if lib1 in by_rule else None)
            acc["final_disagree_fixed"].append(by_rule["final_disagree"]["app_precision"])
        per[v] = {n: mean(x for x in xs if x is not None) for n, xs in acc.items()}
    rows = []
    for n, label in names:
        vals = [per[v][n] for v in VARIANTS]
        rows.append(row(label, [f"{100 * x:.1f}" for x in vals] + [f"{100 * mean(vals):.1f}"]))
    return tabular("lccccccc", [row("Policy", list(HEADER[1:]) + ["Mean"])], rows)


TABLES = {"baselines": baselines, "label_quality": label_quality, "settings": settings,
          "ablation": ablation, "proposers": proposers, "policy_replay": policy_replay}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "tables"))
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    for name, fn in TABLES.items():
        with open(os.path.join(out, f"{name}.tex"), "w") as f:
            f.write("% generated by scripts/make_tables.py from results/ -- do not edit by hand\n" + fn())
    print(f"wrote {len(TABLES)} tables to {out}")


if __name__ == "__main__":
    main()
