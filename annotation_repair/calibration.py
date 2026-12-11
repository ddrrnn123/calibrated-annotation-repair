"""The calibration split (paper, Appendix A).

Patches cut from the same parent image share tissue, stain and annotator, so the split keeps parent
images whole. Parent images are added in ascending order of patch count while the calibration
share stays within 20% of the training patches, which maximizes the number of independent parent
images. The rule is deterministic; on Lizard it gives 158 of 799 patches from 41 of 131 parents.
"""
from __future__ import annotations

import collections
import re


def parent_of(source_sample_id: str) -> str:
    """Lizard patch name to parent image, e.g. 'dpath_60__y580_x891' -> 'dpath_60'."""
    return re.sub(r"__y\d+_x\d+$", "", str(source_sample_id))


def calibration_split(parents: dict, target_frac: float = 0.20) -> dict:
    """parents: image_id -> parent image. Returns calibration and train image ids and parents."""
    per_parent = collections.Counter(parents.values())
    total = sum(per_parent.values())
    calib, rest, n = [], [], 0
    for parent, count in sorted(per_parent.items(), key=lambda kv: (kv[1], kv[0])):
        if (n + count) / total <= target_frac:
            calib.append(parent)
            n += count
        else:
            rest.append(parent)
    cal_set = set(calib)
    return {"calibration": {"parents": sorted(calib),
                            "image_ids": sorted(i for i, p in parents.items() if p in cal_set)},
            "train": {"parents": sorted(rest),
                      "image_ids": sorted(i for i, p in parents.items() if p not in cal_set)}}
