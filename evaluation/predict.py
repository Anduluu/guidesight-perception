"""Run a detector over the street photos and save raw boxes for the full frame and the ROI pass.

    python -m evaluation.predict models/yolo26n-walk.pt photos/ evaluation/predictions/walk.jsonl

Class names are kept as the model gives them, and boxes are in full-frame pixels, so every table in
`evaluation/` is computed later from one file without running the model again.
"""

import argparse
import json
from pathlib import Path

from guidesight.lights import CLASS_CONF, CONFIDENCE_THRESHOLD, roi_crop

COLOUR_CONFIDENCE = 0.05  # class_confidence in models/yolo26n-walk.json


def threshold(label):
    if label.startswith("ped_"):
        return COLOUR_CONFIDENCE
    return CLASS_CONF.get(label, CONFIDENCE_THRESHOLD)


def detect(model, image, dx=0, dy=0):
    result = model.predict(image, imgsz=640, conf=COLOUR_CONFIDENCE, device="cpu", verbose=False)[0]
    boxes = []
    for class_id, score, (x1, y1, x2, y2) in zip(
            result.boxes.cls.int().tolist(), result.boxes.conf.tolist(),
            result.boxes.xyxy.tolist(), strict=True):
        label = result.names[class_id]
        if score >= threshold(label):
            boxes.append({"label": label, "class_id": class_id, "score": round(score, 4),
                          "xyxy": [round(v, 2) for v in (x1 + dx, y1 + dy, x2 + dx, y2 + dy)]})
    return boxes


def main():
    from PIL import Image
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("weights")
    parser.add_argument("photos", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = YOLO(args.weights)
    with args.output.open("w", encoding="utf-8") as handle:
        for path in sorted(args.photos.glob("sg-*.jpg")):
            image = Image.open(path).convert("RGB")
            crop, dx, dy = roi_crop(image)
            row = {"id": path.stem, "size": image.size, "full": detect(model, image),
                   "roi": detect(model, crop, dx, dy)}
            handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
