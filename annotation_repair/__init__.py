"""Calibrated iterative annotation repair (MIDL 2027).

One correction round, given the training-dynamics log of a model trained on the current labels:

    signals.compute_signals      13 training-dynamics signals per candidate pixel
    features.build_pool          candidate pool in the edit direction + 14 spatial-context features
    proposers                    candidate ranking formulas (LLM, blind search, rule library)
    selection.select_formula     the formula most precise on the calibration candidates
    stopping                     break-even precision p* and the calibration break-even rule
    editing.apply_edits          edit the top 10% of the pool, giving the next round's labels
    metrics.label_quality        label Dice and edit precision against clean labels

loop.repair_round chains these steps for one round.
"""

__version__ = "0.1.0"
