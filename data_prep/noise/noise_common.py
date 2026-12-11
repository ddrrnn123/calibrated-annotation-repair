import os
import json
import collections

import cv2
import numpy as np
from PIL import Image


def load_coco(path):
    with open(path) as f:
        return json.load(f)


def group_anns_by_image(coco):
    by_img = collections.defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    return by_img


def polys_to_label_map(anns, h, w):
    label_map = np.zeros((h, w), np.uint16)
    order = []
    for idx, a in enumerate(anns, start=1):
        order.append(a)
        m = seg_to_mask(a["segmentation"], h, w)
        if m is not None and m.any():
            label_map[m > 0] = idx
    return label_map, order


def seg_to_mask(seg, h, w):
    if seg is None:
        return None
    if isinstance(seg, list):
        if len(seg) == 0:
            return None
        m = np.zeros((h, w), np.uint8)
        polys = [np.asarray(p, np.float64).reshape(-1, 2).round().astype(np.int32)
                 for p in seg if len(p) >= 6]
        if polys:
            cv2.fillPoly(m, polys, 1)
        return m
    from pycocotools import mask as maskUtils
    rle = seg
    if isinstance(rle.get("counts"), list):
        rle = maskUtils.frPyObjects(rle, rle["size"][0], rle["size"][1])
    m = maskUtils.decode(rle)
    if m.ndim == 3:
        m = m[..., 0]
    return m.astype(np.uint8)


def mask_to_polys(bin_mask):
    cnts, _ = cv2.findContours(bin_mask.astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 1.0 or len(c) < 3:
            continue
        polys.append(c.reshape(-1).astype(float).tolist())
    if not polys:
        return None, 0, None
    ys, xs = np.where(bin_mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    bbox = [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)]
    return polys, int(bin_mask.sum()), bbox


def label_map_to_anns(label_map, order):
    out = []
    for k, src in enumerate(order, start=1):
        m = label_map == k
        if not m.any():
            continue
        polys, area, bbox = mask_to_polys(m)
        if polys is None:
            continue
        out.append({
            "id": src["id"],
            "image_id": src["image_id"],
            "category_id": src["category_id"],
            "segmentation": polys,
            "area": float(area),
            "bbox": bbox,
            "iscrowd": src.get("iscrowd", 0),
        })
    return out


def nearest_instance(label_map):
    from scipy import ndimage
    bg = label_map == 0
    if not bg.any():
        return label_map.copy(), np.zeros(label_map.shape, np.float64)
    dist, (iy, ix) = ndimage.distance_transform_edt(bg, return_indices=True)
    nearest = label_map[iy, ix]
    return nearest, dist


def select_ids(n_inst, ratio, rng):
    if ratio >= 1.0:
        return set(range(1, n_inst + 1))
    k = int(round(ratio * n_inst))
    if k <= 0:
        return set()
    return set(rng.choice(np.arange(1, n_inst + 1), size=k, replace=False).tolist())


def cat_of(file_name):
    return file_name.split("/")[-2]


def rel_of(file_name, root):
    base = os.path.basename(root.rstrip("/"))
    if file_name.startswith(base + "/"):
        return file_name[len(base) + 1:]
    return file_name


def swap_images(rel, sub):
    parts = rel.split("/")
    parts[parts.index("images")] = sub
    return "/".join(parts)


def read_rgb(path):
    im = np.array(Image.open(path).convert("RGB"))
    return im


def hardlink(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def save_semantic_mask(label_map, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    b = (label_map > 0).astype(np.uint8) * 255
    rgba = np.zeros((*b.shape, 4), np.uint8)
    rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = b
    rgba[..., 3] = 255
    Image.fromarray(rgba).save(path)


def save_instance_map(label_map, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = label_map.astype(np.uint16)
    try:
        im = Image.fromarray(arr, mode="I;16")
    except (ValueError, TypeError):
        im = Image.fromarray(arr)
    im.save(path)


def save_viz(orig_label, new_label, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    o = orig_label > 0
    n = new_label > 0
    viz = np.zeros((*o.shape, 3), np.uint8)
    viz[..., 0] = (n & ~o) * 255
    viz[..., 1] = (n & o) * 255
    viz[..., 2] = (~n & o) * 255
    Image.fromarray(viz).save(path)


def relink_filename(file_name, src_root, dst_root):
    src_base = os.path.basename(src_root.rstrip("/"))
    dst_base = os.path.basename(dst_root.rstrip("/"))
    return file_name.replace(f"{src_base}/", f"{dst_base}/", 1)


def run_dataset(src_root, dst_root, splits, transform_fn, ratio, seed,
                make_viz=False, structure_dirs=("images", "masks", "instances"),
                need_image=False, limit=0):
    rng = np.random.default_rng(seed)
    stats = {}
    for split in splits:
        coco = load_coco(os.path.join(src_root, "annotations", f"{split}.json"))
        by_img = group_anns_by_image(coco)
        img_list = coco["images"][:limit] if limit else coco["images"]
        imgs = {im["id"]: im for im in img_list}
        new_anns = []
        n_inst_before = n_inst_after = 0

        _next = [max((a["id"] for a in coco["annotations"]), default=0) + 1]
        def alloc():
            v = _next[0]; _next[0] += 1; return v

        for im_id, im in imgs.items():
            h, w = im["height"], im["width"]
            anns = by_img.get(im_id, [])
            label_map, order = polys_to_label_map(anns, h, w)
            n_inst = len(order)
            selected = select_ids(n_inst, ratio, rng)
            rel = rel_of(im["file_name"], src_root)
            img_path = os.path.join(src_root, rel)
            image_rgb = read_rgb(img_path) if need_image else None
            new_label, new_order = transform_fn(label_map, order, selected, image_rgb, alloc)

            rebuilt = label_map_to_anns(new_label, new_order)
            new_anns.extend(rebuilt)
            n_inst_before += n_inst
            n_inst_after += len(rebuilt)

            if "images" in structure_dirs:
                hardlink(img_path, os.path.join(dst_root, rel))
            if "masks" in structure_dirs:
                save_semantic_mask(new_label, os.path.join(dst_root, swap_images(rel, "masks")))
            if "instances" in structure_dirs:
                save_instance_map(new_label, os.path.join(dst_root, swap_images(rel, "instances")))
            if make_viz:
                save_viz(label_map, new_label, os.path.join(dst_root, swap_images(rel, "_viz")))

        out = {k: v for k, v in coco.items() if k not in ("images", "annotations")}
        out["images"] = [{**im, "file_name": relink_filename(im["file_name"], src_root, dst_root)}
                         for im in img_list]
        out["annotations"] = new_anns
        ann_dir = os.path.join(dst_root, "annotations")
        os.makedirs(ann_dir, exist_ok=True)
        with open(os.path.join(ann_dir, f"{split}.json"), "w") as f:
            json.dump(out, f)
        stats[split] = {"images": len(out["images"]),
                        "inst_before": n_inst_before, "inst_after": n_inst_after}
    return stats
