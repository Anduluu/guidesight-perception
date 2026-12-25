"""Precision and recall per class on the 56 labelled street photos.

    python -m evaluation.detection walk            # every object
    python -m evaluation.detection walk --near 10  # objects within about 10 m

Matching is greedy and one-to-one per class at IoU >= 0.5, by descending score. With --near, an
object further away is ignored: missing it is no false negative and detecting it no false positive
(like COCO crowd regions). Distance is estimated from box height, a typical object height and an
assumed 70 degree field of view, because the photos carry no EXIF; it was not measured on site.
Traffic lights are never filtered by distance.
"""

import argparse
import math
from collections import Counter

from evaluation.data import GT_CLASSES, ground_truth, normalised, photos, predictions
from guidesight.lights import box_iou

IOU = 0.5
REAL_HEIGHT_M = {"person": 1.7, "bicycle": 1.1, "motorcycle": 1.1, "car": 1.5, "bus": 3.0,
                 "truck": 3.0}


def as_coco_lights(boxes):
    """Count a colour box as a traffic light unless one already overlaps it."""
    kept = []
    lights = [box for box in boxes if box["label"] == "traffic light"]
    for box in sorted(boxes, key=lambda item: -item["score"]):
        if box["label"].startswith("ped_"):
            if any(box_iou(box["xyxy"], other["xyxy"]) >= IOU for other in lights):
                continue
            box = {**box, "label": "traffic light"}
            lights.append(box)
        kept.append(box)
    return kept


def min_height(label, photo, near, hfov):
    """Smallest normalised box height of an object of this class within `near` metres."""
    if not near or label not in REAL_HEIGHT_M:
        return 0.0
    focal = max(photo["width"], photo["height"]) / (2 * math.tan(math.radians(hfov) / 2))
    return focal * REAL_HEIGHT_M[label] / near / photo["height"]


def match(truth, found, minimum):
    """Return (tp, fp, fn) for one class in one photo."""
    near = [box for box in truth if box[3] - box[1] >= minimum]
    far = [box for box in truth if box[3] - box[1] < minimum]
    used, fp = set(), 0
    for box in found:
        overlap, index = max(((box_iou(box, other), i) for i, other in enumerate(near)
                              if i not in used), default=(0, None))
        if overlap >= IOU:
            used.add(index)
        elif box[3] - box[1] >= minimum and all(box_iou(box, other) < IOU for other in far):
            fp += 1
    return len(used), fp, len(near) - len(used)


def evaluate(name, near=None, hfov=70.0):
    """Return {class or "all": Counter(tp, fp, fn)}."""
    info, runs = photos(), predictions(name)
    totals = {label: Counter() for label in [*GT_CLASSES.values(), "all"]}
    for photo, truth in ground_truth().items():
        boxes = as_coco_lights(runs[photo]["full"])
        for label in GT_CLASSES.values():
            found = [normalised(box, runs[photo]["size"]) for box in boxes if box["label"] == label]
            counts = match([box for other, box in truth if other == label], found,
                           min_height(label, info[photo], near, hfov))
            for key in (label, "all"):
                totals[key].update(dict(zip(("tp", "fp", "fn"), counts, strict=True)))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", choices=["coco", "walk"])
    parser.add_argument("--near", type=float, help="ignore objects further than this many metres")
    parser.add_argument("--hfov", type=float, default=70.0, help="assumed field of view, degrees")
    args = parser.parse_args()
    print(f"{'class':14}{'objects':>8}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>7}{'R':>7}")
    for label, c in evaluate(args.name, args.near, args.hfov).items():
        found, objects = c["tp"] + c["fp"], c["tp"] + c["fn"]
        precision = f"{c['tp'] / found:.2f}" if found else "-"
        recall = f"{c['tp'] / objects:.2f}" if objects else "-"
        print(f"{label:14}{objects:8}{c['tp']:5}{c['fp']:5}{c['fn']:5}{precision:>7}{recall:>7}")


if __name__ == "__main__":
    main()
