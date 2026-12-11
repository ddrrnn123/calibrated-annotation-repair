import argparse
import noise_common as C


def make_transform():
    def transform(label_map, order, selected, image=None, alloc=None):
        new = label_map.copy()
        for k in selected:
            new[label_map == k] = 0
        return new, order
    return transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="instance-level COCO dataset root")
    ap.add_argument("--dst", default=None, help="default: <src>_missing_r{ratio}")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--ratio", type=float, default=0.5,
                    help="fraction of instances per image to DROP (default 0.5)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap images/split (0=all)")
    args = ap.parse_args()

    dst = args.dst or f"{args.src.rstrip('/')}_missing_r{args.ratio}"
    print(f"[missing] src={args.src}\n          dst={dst}\n          ratio={args.ratio}")

    stats = C.run_dataset(args.src, dst, args.splits, make_transform(),
                          args.ratio, args.seed, make_viz=args.viz, limit=args.limit)
    for s, v in stats.items():
        print(f"  [{s}] imgs={v['images']} inst {v['inst_before']}->{v['inst_after']}")
    print("[missing] done.")


if __name__ == "__main__":
    main()
