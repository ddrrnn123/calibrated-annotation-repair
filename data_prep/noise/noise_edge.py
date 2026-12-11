import argparse

import cv2
import numpy as np
from skimage.filters import threshold_otsu

import noise_common as C


def luminance(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def dark_mask(image, method, pct):
    gray = luminance(image.astype(np.float64))
    if method == "percentile":
        t = np.percentile(gray, pct)
    else:
        t = threshold_otsu(gray)
    return gray < t


def make_transform(smooth_radius=2, rough_radius=3, min_area=16,
                   dark_method="otsu", dark_pct=30.0, allow_overlap=False,
                   mode="mix", fallback_pct=40.0, min_rough=1):
    se_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                     (2 * smooth_radius + 1,) * 2)
    se_r = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                     (2 * rough_radius + 1,) * 2)

    def smooth_one(inst, orig_self, new, k):
        m = cv2.morphologyEx(inst, cv2.MORPH_OPEN, se_s)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se_s).astype(bool)
        if not allow_overlap:
            m = m & (orig_self | (new == 0))
        if m.sum() < min_area:
            return
        new[orig_self] = 0
        new[m] = k

    def rough_one(inst, new, k, dark, gray):
        ring = (cv2.dilate(inst, se_r).astype(bool)) & ~inst.astype(bool)
        ring_bg = ring & (new == 0) if not allow_overlap else ring
        if ring_bg.sum() == 0:
            return False
        add = ring_bg & dark
        if add.sum() < min_rough:
            vals = gray[ring_bg]
            thr = np.percentile(vals, fallback_pct)
            ys, xs = np.where(ring_bg)
            keep = gray[ys, xs] <= thr
            add = np.zeros_like(ring_bg)
            add[ys[keep], xs[keep]] = True
        new[add] = k
        return True

    def transform(label_map, order, selected, image=None, alloc=None):
        n = len(order)
        if label_map.max() == 0:
            return label_map.copy(), order
        gray = luminance(image.astype(np.float64)) if image is not None else None
        dark = dark_mask(image, dark_method, dark_pct) if image is not None else None
        new = label_map.copy()
        for k in range(1, n + 1):
            orig_self = label_map == k
            inst = orig_self.astype(np.uint8)
            if inst.sum() == 0:
                continue
            do_smooth = (mode == "smooth") or (mode == "mix" and k in selected)
            do_rough = (mode == "rough") or (mode == "mix" and k not in selected)
            if do_smooth:
                smooth_one(inst, orig_self, new, k)
            elif do_rough and dark is not None:
                rough_one(inst, new, k, dark, gray)
        return new, order
    return transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="instance-level COCO dataset root")
    ap.add_argument("--dst", default=None, help="default: <src>_edgenoise")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--mode", choices=["mix", "smooth", "rough"], default="mix",
                    help="mix=50/50 split; smooth/rough=apply one op to all")
    ap.add_argument("--smooth-frac", type=float, default=0.5,
                    help="fraction of instances SMOOTHED (rest roughened) in mix mode")
    ap.add_argument("--smooth-radius", type=int, default=2)
    ap.add_argument("--rough-radius", type=int, default=3)
    ap.add_argument("--dark-method", choices=["otsu", "percentile"], default="otsu")
    ap.add_argument("--dark-percentile", type=float, default=30.0)
    ap.add_argument("--min-area", type=int, default=16)
    ap.add_argument("--fallback-pct", type=float, default=40.0,
                    help="when no ring pixel clears the global dark threshold, take "
                         "the darkest this-percent of the ring background (coverage)")
    ap.add_argument("--allow-overlap", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap images/split (0=all)")
    args = ap.parse_args()

    dst = args.dst or f"{args.src.rstrip('/')}_edgenoise"
    print(f"[edge] src={args.src}\n       dst={dst}\n"
          f"       mode={args.mode} smooth_frac={args.smooth_frac} "
          f"smooth_r={args.smooth_radius} rough_r={args.rough_radius} "
          f"dark={args.dark_method}")

    transform = make_transform(args.smooth_radius, args.rough_radius, args.min_area,
                               args.dark_method, args.dark_percentile,
                               args.allow_overlap, args.mode, args.fallback_pct)
    ratio = args.smooth_frac if args.mode == "mix" else 1.0
    stats = C.run_dataset(args.src, dst, args.splits, transform,
                          ratio, args.seed, make_viz=args.viz,
                          need_image=True, limit=args.limit)
    for s, v in stats.items():
        print(f"  [{s}] imgs={v['images']} inst {v['inst_before']}->{v['inst_after']}")
    print("[edge] done.")


if __name__ == "__main__":
    main()
