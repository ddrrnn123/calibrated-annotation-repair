"""Label masks and pixel ids.

A label set is a directory of class-index PNGs, one per training patch, named `<image_id>.png`:
uint8, 512 x 512, 0 = background, 1..C = cell classes, 255 = ignore. A pixel is identified across
the whole training set by `image_id * 512 * 512 + row * 512 + col`, the convention the training
probe uses when it logs per-pixel predictions.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
from PIL import Image, ImageDraw

IGNORE = 255
TILE = 512


def pixel_ids(image_id: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    return np.int64(image_id) * (TILE * TILE) + rows.astype(np.int64) * TILE + cols.astype(np.int64)


def image_of(idx: np.ndarray) -> np.ndarray:
    return idx // (TILE * TILE)


def row_col(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    off = idx % (TILE * TILE)
    return off // TILE, off % TILE


def mask_path(root: str, image_id: int) -> str:
    return os.path.join(root, f"{int(image_id)}.png")


def read_mask(root: str, image_id: int) -> np.ndarray:
    return np.array(Image.open(mask_path(root, image_id)), dtype=np.uint8)


def write_mask(root: str, image_id: int, mask: np.ndarray) -> None:
    os.makedirs(root, exist_ok=True)
    Image.fromarray(np.asarray(mask, dtype=np.uint8), mode="L").save(mask_path(root, image_id))


def image_ids(root: str) -> list[int]:
    return sorted(int(f[:-4]) for f in os.listdir(root) if f.endswith(".png"))


def copy_label_set(src: str, dst: str) -> None:
    shutil.copytree(src, dst)


def render_coco_polygons(anns: list[dict], cat_to_channel: dict[int, int], h: int, w: int) -> np.ndarray:
    """Rasterize one image's COCO polygon annotations into a class-index mask, the way the
    training data loader does: one binary channel per class drawn with PIL (outline and fill),
    the last class wins where classes overlap, and pixels covered by more than one class become
    IGNORE."""
    n = len(cat_to_channel)
    channels = [Image.new("1", (w, h), 0) for _ in range(n)]
    for ann in anns:
        ch = cat_to_channel.get(int(ann.get("category_id", -1)))
        if ch is None or ch >= n:
            continue
        draw = ImageDraw.Draw(channels[ch])
        for poly in ann.get("segmentation", []):
            if not isinstance(poly, list) or len(poly) < 6:
                continue
            draw.polygon(list(zip(poly[0::2], poly[1::2])), outline=1, fill=1)
    arrays = [np.asarray(c, dtype=np.uint8) for c in channels]
    overlap = np.stack(arrays, axis=0).sum(axis=0) > 1
    out = np.zeros((h, w), dtype=np.uint8)
    for index, values in enumerate(arrays, start=1):
        out[values > 0] = index
    out[overlap] = IGNORE
    return out
