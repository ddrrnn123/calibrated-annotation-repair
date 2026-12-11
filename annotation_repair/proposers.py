"""Formula proposers: where the candidate ranking formulas come from (paper, Section 2.2).

The loop does not depend on how formulas are produced; it only scores what a proposer supplies.

    LLMProposer   24 formulas from an LLM (Qwen3-32B, greedy, thinking mode, served with vLLM),
                  given the edit direction, p* and summary statistics of the pool, never an
                  image, a label or a formula's score. Needs `pip install vllm transformers`.
    BlindSearch   24 random formulas over the same features, a fresh draw every round
    RuleLibrary   the 54 single-feature rules (each of the 27 features and its negation)
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from .features import CONTEXT_FEATURES, FEATURES
from .signals import SIGNALS

N_PROPOSALS = 24
SEED = 42

# The prompt is frozen: its SHA-256 is recorded with every proposal file in results/llm_proposals/.
PROMPT = """You are designing a ranking function for a label-correction pipeline.

SETTING. A segmentation model was trained on noisy labels. We have a pool of candidate PIXELS
that may be mislabelled. We will edit a fixed number of the highest-ranked pixels, and we want
the edited pixels to be the ones that are genuinely mislabelled. Your job is to write the
scoring function that ranks them. Pixels are edited individually: a cell can be grown, shrunk
or reshaped pixel by pixel, not only kept or removed as a whole.

DIRECTION: {direction}
  bg2c = the pixel is labelled background and we would paint it as the model's predicted cell
         class. An edit is CORRECT if the pixel truly belongs to a cell of that class.
  c2bg = the pixel is labelled as a cell and we would erase it to background.
         An edit is CORRECT if the pixel truly was background.

A pixel is worth editing when the probability it is genuinely mislabelled exceeds p* = {pstar}.
Below that threshold, editing it makes the labels worse rather than better.

POOL: {n_pool} candidate pixels.

AVAILABLE FEATURES, one value per pixel. All are computed from the noisy labels and the model's
own training behaviour; none of them tells you whether an edit is correct.

Training-dynamics signals (each summarises how the model's prediction for this pixel behaved
across training epochs; all are scaled so larger = the model disagreed with the noisy label
more, except `memorization` which can be negative):
{signal_block}

Pixel context (a "region" is the 8-connected group of candidate pixels this pixel belongs to;
a "labelled cell" is a connected cell in the noisy label):
{extra_block}

Predicted class share in the pool (`pred_class`):
{class_block}

Pairwise Spearman correlations between the signals (so you can see which carry the same
information):
{corr_block}

WHAT TO WRITE. A single Python expression per proposal, higher = edit this pixel sooner.
Allowed: the feature names above; the functions log1p, sqrt, abs, clip(x,lo,hi),
minimum(a,b), maximum(a,b), where(cond,a,b), rank(x) (percentile rank in [0,1]), zscore(x);
the operators + - * / ** and a single comparison (which yields 0/1). Nothing else -- no
imports, attributes, subscripts, lambdas or comprehensions, and no variable assignment.

Give {n} DIFFERENT proposals that reflect DIFFERENT hypotheses about what makes a pixel worth
editing, not {n} variations of one idea. For each, state the hypothesis in one sentence.
You will not be told how any proposal scored, so do not plan to iterate.

Return JSON only:
{{"proposals": [{{"expression": "...", "hypothesis": "..."}}]}}
"""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()

SCHEMA = {
    "type": "object",
    "properties": {"proposals": {"type": "array", "items": {
        "type": "object",
        "properties": {"expression": {"type": "string"}, "hypothesis": {"type": "string"}},
        "required": ["expression", "hypothesis"]}}},
    "required": ["proposals"],
}


def render_prompt(summary: dict, n: int = N_PROPOSALS) -> str:
    """Fill the prompt from a pool summary (features.summarize_pool)."""
    fmt = lambda q: "  ".join(f"{x:.4g}" for x in q)                       # noqa: E731
    sb = "\n".join(f"  {s:22s} min/p10/p25/med/p75/p90/max:  {fmt(summary['deciles'][s])}"
                   for s in SIGNALS)
    eb = "\n".join(f"  {e:24s} {summary['definitions'][e]}\n"
                   f"  {'':24s} min/p10/p25/med/p75/p90/max:  {fmt(summary['deciles'][e])}"
                   for e in CONTEXT_FEATURES if e != "pred_class")
    cb = "  " + "  ".join(f"class {c}: {p:.1%}" for c, p in sorted(summary["pred_class_share"].items()))
    names, R = summary["signal_corr"]["names"], summary["signal_corr"]["matrix"]
    rows = ["        " + "".join(f"{s[:7]:>8}" for s in names)]
    rows += [f"  {s[:6]:6s}" + "".join(f"{R[i][j]:>8.2f}" for j in range(len(names)))
             for i, s in enumerate(names)]
    return PROMPT.format(direction=summary["direction"], pstar=f"{summary['pstar']:.3f}",
                         n_pool=f"{summary['n_pool']:,}", signal_block=sb, extra_block=eb,
                         class_block=cb, corr_block="\n".join(rows), n=n)


# ---- LLM ---------------------------------------------------------------------------------------
def _extract_json(text: str):
    """The last brace block without nested braces that parses as JSON, if any."""
    best = None
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            best = json.loads(m.group(0))
        except Exception:
            continue
    return best


def _has_required_keys(parsed, schema) -> bool:
    if not isinstance(parsed, dict):
        return False
    props = schema.get("properties", {})
    return all(k in parsed for k in (schema.get("required") or list(props)))


class LLMProposer:
    """Two calls per round at most. The first lets the model reason and answer freely. If its
    answer does not parse into the schema, a second, schema-constrained call of the same model
    copies the proposals out of the first answer's text. A first answer cut off at the token
    limit is refused rather than copied, since it never reached a conclusion."""

    n_valid = None                          # invalid proposals are counted, not replaced

    def __init__(self, model: str, max_model_len: int = 28672, max_tokens: int = 24576,
                 gpu_memory_utilization: float = 0.93, tensor_parallel_size: int = 1):
        from vllm import LLM                # optional dependency
        self.model = model
        self.max_model_len, self.max_tokens = max_model_len, max_tokens
        self.llm = LLM(model=model, seed=SEED, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization,
                       tensor_parallel_size=tensor_parallel_size, trust_remote_code=True)
        self.tok = self.llm.get_tokenizer()
        self.last = None

    def _chat(self, prompt: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True)

    def generate(self, prompt: str) -> dict:
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        chat = self._chat(prompt)
        budget = min(self.max_tokens, self.max_model_len - len(self.tok.encode(chat)) - 64)
        o1 = self.llm.generate([chat], SamplingParams(temperature=0.0, max_tokens=budget, seed=SEED))[0].outputs[0]
        out1, truncated = o1.text, o1.finish_reason == "length"
        parsed, used_pass2 = _extract_json(out1), False
        if not _has_required_keys(parsed, SCHEMA):
            used_pass2 = True
            ask = ("Below is an analysis that ends in a decision. Report that decision as "
                   "JSON with keys 'choice' and 'rationale'. Do not change the decision.\n\n"
                   + out1[-6000:])
            sp = SamplingParams(temperature=0.0, max_tokens=max(1024, 400 * N_PROPOSALS), seed=SEED,
                                structured_outputs=StructuredOutputsParams(json=SCHEMA))
            out2 = self.llm.generate([self._chat(ask)], sp)[0].outputs[0].text
            try:
                parsed = json.loads(out2)
            except json.JSONDecodeError:
                parsed = {"_pass2_unparsed": True}
        self.last = {"prompt": prompt, "pass1_raw": out1, "pass1_finish_reason": o1.finish_reason,
                     "used_pass2": used_pass2, "max_tokens": budget}
        if parsed.get("_pass2_unparsed") or (truncated and used_pass2):
            raise RuntimeError("the LLM returned no usable proposals this round")
        return parsed

    def candidates(self, summary: dict, round_k: int):
        raw = self.generate(render_prompt(summary))
        props = [{"expression": p.get("expression", ""), "hypothesis": p.get("hypothesis", "")}
                 for p in raw.get("proposals", [])][:N_PROPOSALS]
        return props


class StoredProposals:
    """Replays the proposals recorded in results/llm_proposals/ instead of calling the LLM."""

    n_valid = None

    def __init__(self, path_for_round):
        self.path_for_round = path_for_round       # callable: round -> JSON path

    def candidates(self, summary: dict, round_k: int):
        with open(self.path_for_round(round_k)) as f:
            return json.load(f)["proposals"]


# ---- blind search and the rule library ---------------------------------------------------------
def random_formula(rng, names) -> str:
    """One to three random features, each optionally wrapped in rank, log1p or a negation,
    joined by random +, - or *."""
    f = lambda: str(rng.choice(names))                                      # noqa: E731
    k = int(rng.integers(1, 4))
    parts = []
    for _ in range(k):
        t = f()
        r = rng.random()
        if r < 0.25:
            t = f"rank({t})"
        elif r < 0.40:
            t = f"log1p({t})"
        elif r < 0.50:
            t = f"-{t}"
        parts.append(t)
    op = lambda: str(rng.choice(["+", "-", "*"]))                           # noqa: E731
    e = parts[0]
    for q in parts[1:]:
        e = f"({e} {op()} {q})"
    return e


class BlindSearch:
    """A fresh draw of formulas every round, seeded by the round (seed 42 + k - 1). Draws stop
    at 24 formulas that evaluate, or after 120 draws."""

    n_valid = N_PROPOSALS

    def __init__(self, seed: int = SEED, max_draws: int = 5 * N_PROPOSALS):
        self.seed, self.max_draws = seed, max_draws

    def candidates(self, summary: dict, round_k: int):
        rng = np.random.default_rng(self.seed + round_k - 1)
        names = list(FEATURES)
        for _ in range(self.max_draws):
            yield {"expression": random_formula(rng, names)}


class RuleLibrary:
    """Each feature and its negation, in feature order; ties go to the first rule."""

    n_valid = None

    def candidates(self, summary: dict, round_k: int):
        return [{"expression": r} for f in FEATURES for r in (f, f"-{f}")]
