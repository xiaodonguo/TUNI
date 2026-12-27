"""Second, independent mIoU: from prediction images and ground truth labels only (no code of the authors).

Usage: recompute.py <dataset> <folder of colour prediction images> [file suffix after the label name]
The authors' release holds two sets of FMB images, 00043.png and 00043.png.png (suffix ".png").
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(os.environ.get("TUNI_DATA", "/data"))
# Colours copied from toolbox/datasets/{FMB,pst900,CART}.py
COLOURS = {
    "fmb": [(0, 0, 0), (179, 228, 228), (181, 57, 133), (67, 162, 177), (200, 178, 50), (132, 45, 199),
            (66, 172, 84), (179, 73, 79), (76, 99, 166), (66, 121, 253), (137, 165, 91), (155, 97, 152),
            (105, 153, 140), (222, 215, 158), (135, 113, 90)],
    "pst900": [(0, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 255)],
    "cart": [(255, 36, 0), (0, 0, 0), (242, 216, 196), (89, 70, 54), (166, 166, 166), (82, 89, 90),
             (155, 230, 0), (0, 138, 53), (0, 216, 245), (13, 127, 252), (255, 249, 0), (254, 0, 170)],
}
LABELS = {"fmb": "FMB/test/Label", "pst900": "PST900/test/labels", "cart": "CART/annotations"}
FIRST = {"fmb": 0, "pst900": 0, "cart": 2}  # first class that the authors' metric averages


def main():
    name, folder = sys.argv[1], Path(sys.argv[2])
    suffix = sys.argv[3] if len(sys.argv) > 3 else ""
    colours = np.array(COLOURS[name], dtype=np.int64)
    codes = colours @ np.array([65536, 256, 1])
    n = len(codes)
    inter, gt_px, pred_px = (np.zeros(n) for _ in range(3))
    per_image = []
    images = unknown = missing = 0
    for label_path in sorted((DATA / LABELS[name]).glob("*.png")):
        pred_path = folder / (label_path.name + suffix)
        if not pred_path.exists():
            missing += 1
            continue
        pred_rgb = np.asarray(Image.open(pred_path).convert("RGB"), dtype=np.int64) @ np.array([65536, 256, 1])
        label = Image.open(label_path)
        if label.size != pred_rgb.shape[::-1]:
            label = label.resize(pred_rgb.shape[::-1], Image.NEAREST)
        label = np.asarray(label)
        valid = label < n
        image_iou = []
        known = np.zeros(pred_rgb.shape, dtype=bool)
        for c in range(n):
            p = (pred_rgb == codes[c]) & valid
            g = label == c
            known |= pred_rgb == codes[c]
            both = np.count_nonzero(p & g)
            inter[c] += both
            gt_px[c] += np.count_nonzero(g)
            pred_px[c] += np.count_nonzero(p)
            if g.any() and c >= FIRST[name]:
                image_iou.append(both / np.count_nonzero(p | g))
        unknown += np.count_nonzero(~known)
        per_image.append(np.mean(image_iou) if image_iou else np.nan)
        images += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = inter / (gt_px + pred_px - inter)
        acc = inter / gt_px
    first = FIRST[name]
    result = {
        "images": images, "missing": missing, "pixels_of_unknown_colour": int(unknown),
        "miou_authors_definition": 100 * np.nanmean(iou[first:]),
        "macc_authors_definition": 100 * np.nanmean(acc[first:]),
        "miou_all_classes": 100 * np.nanmean(iou),
        "miou_without_class_0": 100 * np.nanmean(iou[1:]),
        "miou_mean_over_images": 100 * np.nanmean(per_image),
        "iou": [None if np.isnan(v) else round(100 * v, 2) for v in iou],
        "gt_pixel_share_percent": [round(100 * v, 3) for v in gt_px / gt_px.sum()],
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
