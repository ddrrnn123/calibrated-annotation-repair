import os
import argparse

import numpy as np

import noise_common as C


def make_transform(frac, mode="linear"):
    grow_factor = ((1.0 + frac) ** 2 - 1.0) if mode == "linear" else frac

    def transform(label_map, order, selected, image=None, alloc=None):
        if label_map.max() == 0 or not selected:
            return label_map.copy(), order
        nearest, dist = C.nearest_instance(label_map)
        bg = label_map == 0
        new = label_map.copy()
        for k in selected:
            area_k = int((label_map == k).sum())
            if area_k == 0:
                continue
            budget = int(round(grow_factor * area_k))
            if budget <= 0:
                continue
            owned = bg & (nearest == k)
            ys, xs = np.where(owned)
            if len(xs) == 0:
                continue
            d = dist[ys, xs]
            take = np.argsort(d, kind="stable")[:budget]
            new[ys[take], xs[take]] = k
        return new, order
    return transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="instance-level COCO dataset root")
    ap.add_argument("--dst", default=None, help="default: <src>_expand_f{frac}")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--frac", type=float, default=0.5,
                    help="grow magnitude (default 0.5); see --mode")
    ap.add_argument("--mode", choices=["linear", "area"], default="linear",
                    help="linear=+frac on radius/diameter (x(1+frac)^2 area); "
                         "area=+frac on area (default linear)")
    ap.add_argument("--ratio", type=float, default=1.0,
                    help="fraction of instances per image to perturb (default 1.0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap images/split (0=all)")
    args = ap.parse_args()

    tag = "lin" if args.mode == "linear" else "area"
    dst = args.dst or f"{args.src.rstrip('/')}_expand_{tag}{args.frac:g}"
    print(f"[expand] src={args.src}\n         dst={dst}\n"
          f"         mode={args.mode} frac=+{args.frac} ratio={args.ratio}")

    transform = make_transform(args.frac, args.mode)
    stats = C.run_dataset(args.src, dst, args.splits, transform,
                          args.ratio, args.seed, make_viz=args.viz, limit=args.limit)
    for s, v in stats.items():
        print(f"  [{s}] imgs={v['images']} inst {v['inst_before']}->{v['inst_after']}")
    print("[expand] done.")


if __name__ == "__main__":
    main()
