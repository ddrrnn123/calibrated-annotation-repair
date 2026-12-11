import argparse

import cv2
import numpy as np
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu

import noise_common as C


def detect_candidates(image_rgb, channel, thr, ksize=3):
    rgb = image_rgb.astype(np.float64) / 255.0
    hed = rgb2hed(rgb)
    ch = hed[:, :, channel]
    rng = ch.max() - ch.min()
    ch = (ch - ch.min()) / (rng + 1e-8)
    t = threshold_otsu(ch) if thr is None else thr
    m = (ch > t).astype(np.uint8) * 255
    k = np.ones((ksize, ksize), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m > 0


def _centroids(label_map, n):
    cs = []
    for k in range(1, n + 1):
        ys, xs = np.where(label_map == k)
        if len(xs):
            cs.append((xs.mean(), ys.mean()))
    return cs


def make_transform(channel, thr, min_area, max_area, ratio):
    import math

    def transform(label_map, order, selected, image=None, alloc=None):
        new = label_map.copy()
        new_order = list(order)
        n = len(order)
        limit = math.ceil(ratio * n)
        if limit <= 0 or n == 0 or image is None:
            return new, new_order
        cat_id = order[0]["category_id"]
        img_id = order[0]["image_id"]

        cand = detect_candidates(image, channel, thr) & (label_map == 0)
        cnts, _ = cv2.findContours(cand.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        existing = _centroids(label_map, n)

        scored = []
        used = np.zeros_like(cand, bool)
        for c in cnts:
            cm = np.zeros(cand.shape, np.uint8)
            cv2.drawContours(cm, [c], -1, 1, thickness=cv2.FILLED)
            cm = (cm > 0) & (label_map == 0) & ~used
            area = int(cm.sum())
            if area < min_area or area > max_area:
                continue
            ys, xs = np.where(cm)
            cx, cy = xs.mean(), ys.mean()
            d = min((np.hypot(cx - ex, cy - ey) for ex, ey in existing), default=1e9)
            scored.append((d, cm))
            used |= cm
        scored.sort(key=lambda x: x[0])

        next_label = n
        added = 0
        for _, cm in scored:
            if added >= limit:
                break
            next_label += 1
            new[cm] = next_label
            new_order.append({"id": alloc(), "image_id": img_id,
                              "category_id": cat_id, "iscrowd": 0})
            added += 1
        return new, new_order
    return transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="instance-level COCO dataset root")
    ap.add_argument("--dst", default=None, help="default: <src>_adding_r{ratio}")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--ratio", type=float, default=0.5,
                    help="add up to ratio x (#existing instances) FPs (default 0.5)")
    ap.add_argument("--channel", type=int, default=0,
                    help="rgb2hed channel: 0=H, 1=E, 2=DAB (default 0)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="fixed [0,1] threshold on the normalized channel (default: Otsu)")
    ap.add_argument("--min-area", type=int, default=15,
                    help="min FP blob area (default 15; small dark nuclei)")
    ap.add_argument("--max-area", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap images/split (0=all)")
    args = ap.parse_args()

    dst = args.dst or f"{args.src.rstrip('/')}_adding_r{args.ratio}"
    print(f"[adding] src={args.src}\n         dst={dst}\n"
          f"         ratio={args.ratio} channel={args.channel} thr={args.threshold} "
          f"area=({args.min_area},{args.max_area})")

    transform = make_transform(args.channel, args.threshold, args.min_area, args.max_area, args.ratio)
    stats = C.run_dataset(args.src, dst, args.splits, transform,
                          args.ratio, args.seed, make_viz=args.viz,
                          need_image=True, limit=args.limit)
    for s, v in stats.items():
        print(f"  [{s}] imgs={v['images']} inst {v['inst_before']}->{v['inst_after']}")
    print("[adding] done.")


if __name__ == "__main__":
    main()
