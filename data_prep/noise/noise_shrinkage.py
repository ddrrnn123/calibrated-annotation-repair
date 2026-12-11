import os
import argparse

import numpy as np
from scipy import ndimage

import noise_common as C


def make_transform(frac, min_area, keep, mode="linear"):
    keep_factor = ((1.0 - frac) ** 2) if mode == "linear" else (1.0 - frac)

    def transform(label_map, order, selected, image=None, alloc=None):
        if label_map.max() == 0 or not selected:
            return label_map.copy(), order
        new = label_map.copy()
        for k in selected:
            m = label_map == k
            area = int(m.sum())
            if area <= min_area:
                continue
            keep_n = int(round(keep_factor * area))
            keep_n = max(keep_n, min_area)
            if keep_n >= area:
                continue
            din = ndimage.distance_transform_edt(m)
            ys, xs = np.where(m)
            dvals = din[ys, xs]
            core = np.argsort(dvals, kind="stable")[::-1][:keep_n]
            kept = np.zeros_like(m)
            kept[ys[core], xs[core]] = True
            if keep == "largest":
                lbl, n = ndimage.label(kept)
                if n > 1:
                    sizes = ndimage.sum(np.ones_like(lbl), lbl, range(1, n + 1))
                    biggest = int(np.argmax(sizes)) + 1
                    big = lbl == biggest
                    if big.sum() >= min_area:
                        kept = big
            new[m] = 0
            new[kept] = k
        return new, order
    return transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="instance-level COCO dataset root")
    ap.add_argument("--dst", default=None, help="default: <src>_shrink_f{frac}")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--frac", type=float, default=0.5,
                    help="shrink magnitude (default 0.5); see --mode")
    ap.add_argument("--mode", choices=["linear", "area"], default="linear",
                    help="linear=-frac on radius/diameter (x(1-frac)^2 area); "
                         "area=-frac on area (default linear)")
    ap.add_argument("--ratio", type=float, default=1.0,
                    help="fraction of instances per image to perturb (default 1.0 = all)")
    ap.add_argument("--min-area", type=int, default=16,
                    help="kept area floor; instances <= this are left unchanged")
    ap.add_argument("--keep", choices=["largest", "all"], default="largest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap images/split (0=all)")
    args = ap.parse_args()

    tag = "lin" if args.mode == "linear" else "area"
    dst = args.dst or f"{args.src.rstrip('/')}_shrink_{tag}{args.frac:g}"
    print(f"[shrink] src={args.src}\n         dst={dst}\n"
          f"         mode={args.mode} frac=-{args.frac} ratio={args.ratio} "
          f"min_area={args.min_area} keep={args.keep}")

    transform = make_transform(args.frac, args.min_area, args.keep, args.mode)
    stats = C.run_dataset(args.src, dst, args.splits, transform,
                          args.ratio, args.seed, make_viz=args.viz, limit=args.limit)
    for s, v in stats.items():
        print(f"  [{s}] imgs={v['images']} inst {v['inst_before']}->{v['inst_after']}")
    print("[shrink] done.")


if __name__ == "__main__":
    main()
