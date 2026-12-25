"""The 31 pedestrian signals straight ahead: how many are found, and what colour is reported.

    python -m evaluation.front_lights

Every setup uses the same photos, thresholds and matching rule, so the rows can be compared. The
state comes from the shipped code path (`merge_boxes`, then `pedestrian_lights`).
"""

from collections import Counter

from evaluation.data import front_lights, normalised, predictions
from guidesight.detection_model import light_rule, read_manifest
from guidesight.lights import LIGHT_LABELS, box_iou, merge_boxes, pedestrian_lights

SETUPS = [(name, roi) for name in ("coco", "walk") for roi in (False, True)]
RULES = {"coco": None, "walk": light_rule(read_manifest("yolo26n-walk"))}


def lights(name, row, roi):
    boxes = merge_boxes(row["full"], row["roi"]) if roi else row["full"]
    return [box for box in pedestrian_lights(boxes, RULES[name]) if box["label"] in LIGHT_LABELS]


def found(name, roi, iou):
    """Number of front signals overlapped by any light box at the given IoU."""
    runs = predictions(name)
    return sum(any(box_iou(normalised(box, runs[photo]["size"]), truth) >= iou
                   for box in lights(name, runs[photo], roi))
               for photo, _, truth in front_lights())


def states(name, roi, iou=0.3):
    """Counter of (true colour, reported state); a signal without a light box is "missed".

    When several boxes overlap a signal, the pedestrian-light box with the best overlap decides.
    """
    runs = predictions(name)
    counts = Counter()
    for photo, colour, truth in front_lights():
        hits = [(box.get("light_state") is not None,
                 box_iou(normalised(box, runs[photo]["size"]), truth),
                 box.get("light_state") or "unknown") for box in lights(name, runs[photo], roi)]
        hits = [hit for hit in hits if hit[1] >= iou]
        counts[colour, max(hits)[2] if hits else "missed"] += 1
    return counts


def main():
    total = len(front_lights())
    print(f"Front signals found, of {total}\n{'setup':24}{'IoU 0.5':>9}{'IoU 0.3':>9}")
    for name, roi in SETUPS:
        label = f"{name}, {'full frame + ROI' if roi else 'full frame'}"
        print(f"{label:24}{found(name, roi, 0.5):9}{found(name, roi, 0.3):9}")
    print("\nState reported by the walk model (IoU 0.3)")
    for roi in (False, True):
        print("full frame + ROI" if roi else "full frame", dict(states("walk", roi)))


if __name__ == "__main__":
    main()
