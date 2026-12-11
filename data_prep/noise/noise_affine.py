import argparse

import cv2
import numpy as np

import noise_common as C


def _warp_instance(mask, angle, dx, dy):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return mask
    cx, cy = float(xs.mean()), float(ys.mean())
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    M[0, 2] += dx
    M[1, 2] += dy
    h, w = mask.shape
    return cv2.warpAffine(mask.astype(np.uint8), M, (w, h),
                          flags=cv2.INTER_NEAREST, borderValue=0)


def make_transform(mode, max_angle, max_translate, min_area, allow_overlap, seed):
    rng = np.random.default_rng(seed)

    def _rand():
        a = rng.uniform(-max_angle, max_angle)
        dx = rng.uniform(-max_translate, max_translate)
        dy = rng.uniform(-max_translate, max_translate)
        return a, dx, dy

    def transform(label_map, order, selected, image=None, alloc=None):
        n = len(order)
        if label_map.max() == 0:
            return label_map.copy(), order

        if mode == "global":
            a, dx, dy = _rand()
            ys, xs = np.where(label_map > 0)
            cx, cy = float(xs.mean()), float(ys.mean())
            M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
            M[0, 2] += dx
            M[1, 2] += dy
            h, w = label_map.shape
            new = cv2.warpAffine(label_map.astype(np.uint16), M, (w, h),
                                 flags=cv2.INTER_NEAREST, borderValue=0)
            return new, order

        new = label_map.copy()
        for k in range(1, n + 1):
            if k not in selected:
                continue
            inst = (label_map == k).astype(np.uint8)
            if inst.sum() == 0:
                continue
            a, dx, dy = _rand()
            warped = _warp_instance(inst, a, dx, dy)
            region = warped > 0
            if region.sum() < min_area:
                continue
            new[label_map == k] = 0
            if not allow_overlap:
                region = region & (new == 0)
                if region.sum() < min_area:
                    new[label_map == k] = k
                    continue
            new[region] = k
        return new, order
    return transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="instance-level COCO dataset root")
    ap.add_argument("--dst", default=None, help="default: <src>_affine_a{angle}t{trans}")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--mode", choices=["instance", "global"], default="instance")
    ap.add_argument("--ratio", type=float, default=0.5,
                    help="fraction of instances per image to perturb (instance mode)")
    ap.add_argument("--max-angle", type=float, default=30.0,
                    help="rotation drawn uniformly from [-a, +a] degrees")
    ap.add_argument("--max-translate", type=float, default=10.0,
                    help="x/y shift drawn uniformly from [-t, +t] pixels")
    ap.add_argument("--min-area", type=int, default=16,
                    help="if the displaced mask is smaller than this, keep original")
    ap.add_argument("--allow-overlap", action="store_true",
                    help="let displaced masks overwrite neighbouring instances")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap images/split (0=all)")
    args = ap.parse_args()

    dst = args.dst or f"{args.src.rstrip('/')}_affine_a{args.max_angle:g}t{args.max_translate:g}"
    print(f"[affine] src={args.src}\n         dst={dst}\n"
          f"         mode={args.mode} ratio={args.ratio} max_angle={args.max_angle} "
          f"max_translate={args.max_translate} allow_overlap={args.allow_overlap}")

    transform = make_transform(args.mode, args.max_angle, args.max_translate,
                               args.min_area, args.allow_overlap, args.seed)
    stats = C.run_dataset(args.src, dst, args.splits, transform,
                          args.ratio, args.seed, make_viz=args.viz, limit=args.limit)
    for s, v in stats.items():
        print(f"  [{s}] imgs={v['images']} inst {v['inst_before']}->{v['inst_after']}")
    print("[affine] done.")


if __name__ == "__main__":
    main()
