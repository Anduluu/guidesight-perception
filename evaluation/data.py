"""Load the committed ground truth and predictions; boxes become normalised xyxy."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Class ids of the makesense.ai export (they differ from COCO's own order).
GT_CLASSES = {0: "person", 1: "bicycle", 2: "motorcycle", 3: "car", 4: "bus", 5: "truck",
              10: "traffic light"}


def photos():
    """Return {photo id: {width, height, lighting}}."""
    with (HERE / "photos.csv").open(encoding="utf-8") as handle:
        return {row["id"]: {"width": int(row["width"]), "height": int(row["height"]),
                            "lighting": row["lighting"]} for row in csv.DictReader(handle)}


def ground_truth():
    """Return {photo id: [(class, box)]}. Line order is kept, because light ids depend on it."""
    truth = {}
    for path in sorted((HERE / "ground_truth").glob("*.txt")):
        truth[path.stem] = []
        for line in path.read_text().splitlines():
            class_id, *values = line.split()
            if int(class_id) in GT_CLASSES:
                x, y, w, h = map(float, values)
                truth[path.stem].append((GT_CLASSES[int(class_id)],
                                         [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    return truth


def front_lights():
    """Return [(photo id, colour, box)] for the pedestrian signals straight ahead."""
    truth = ground_truth()
    lights = []
    with (HERE / "front_lights.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            photo, index = row["light_id"].rsplit("-", 1)
            boxes = [box for label, box in truth[photo] if label == "traffic light"]
            lights.append((photo, row["color"], boxes[int(index) - 1]))
    return lights


def predictions(name):
    """Return {photo id: {"size", "full", "roi"}} as written by `evaluation.predict`."""
    lines = (HERE / "predictions" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


def normalised(box, size):
    x1, y1, x2, y2 = box["xyxy"]
    return [x1 / size[0], y1 / size[1], x2 / size[0], y2 / size[1]]
