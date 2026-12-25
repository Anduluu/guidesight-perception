"""Traffic-light post-processing: a second look at the centre, one safe state per lamp.

Order in the live pipeline: detect on the full frame, detect again on `roi_crop`, `merge_boxes`,
`pedestrian_lights`, `mark_front_light`. A box is a dict with `xyxy` (pixels), `score`, `class_id`
and `label`. No Torch or image library is imported.
"""

CONFIDENCE_THRESHOLD = 0.25
CLASS_CONF = {"traffic light": 0.12}  # small lights score low; every other class keeps 0.25
TRAFFIC_LIGHT = "traffic light"
PEDESTRIAN_LIGHT = "pedestrian light"
LIGHT_LABELS = frozenset({TRAFFIC_LIGHT, PEDESTRIAN_LIGHT, "ped_red", "ped_green", "ped_off"})
LIGHT_GROUP_IOU = 0.3
ROI_X_FRACTION = (0.3, 0.7)
ROI_Y_FRACTION = (0.0, 0.55)
MERGE_IOU = 0.5


def roi_crop(image):
    """Cut the centre-top region where the signal ahead appears, at native resolution.

    Returns (crop, x_offset, y_offset), or None when the crop would be empty. At 640 px input the
    crop is scaled down far less than the full frame, so a distant lamp keeps more pixels.
    """
    x1, x2 = (round(image.width * value) for value in ROI_X_FRACTION)
    y1, y2 = (round(image.height * value) for value in ROI_Y_FRACTION)
    if x2 <= x1 or y2 <= y1:
        return None
    return image.crop((x1, y1, x2, y2)), x1, y1


def box_iou(a, b):
    """Intersection over union of two xyxy boxes; 0 for zero-area pairs."""
    inter = (max(0.0, min(a[2], b[2]) - max(a[0], b[0])) *
             max(0.0, min(a[3], b[3]) - max(a[1], b[1])))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_boxes(full_boxes, roi_boxes, iou=MERGE_IOU):
    """Add the ROI pass's light boxes (already in full-frame pixels) to the full-frame boxes.

    Only lights are taken from the ROI, so the second pass cannot duplicate a person or a car.
    Class-aware greedy NMS runs on the lights; all other boxes are returned untouched, in order.
    """
    roi_lights = [box for box in roi_boxes if box["label"] in LIGHT_LABELS]
    if not roi_lights:
        return full_boxes
    others = [box for box in full_boxes if box["label"] not in LIGHT_LABELS]
    lights = [*(box for box in full_boxes if box["label"] in LIGHT_LABELS), *roi_lights]
    kept = []
    for box in sorted(lights, key=lambda item: item["score"], reverse=True):
        if all(box["class_id"] != other["class_id"] or box_iou(box["xyxy"], other["xyxy"]) <= iou
               for other in kept):
            kept.append(box)
    return [*others, *kept]


def pedestrian_lights(boxes, rule):
    """Replace colour-class boxes with one `pedestrian light` box per lamp and a safe state.

    Colour boxes overlapping at IoU >= 0.3 are one lamp. The state is green only if the best green
    score reaches the calibrated threshold and beats the best red score, red if there is any red
    box, otherwise unknown. The class name never carries the colour, so no consumer can announce
    green without passing the threshold. `rule` comes from `detection_model.light_rule`; None (the
    COCO model) returns the boxes unchanged.
    """
    if rule is None:
        return boxes
    red, green, off = rule["classes"]
    colour = sorted((box for box in boxes if box["label"] in rule["classes"]),
                    key=lambda box: box["score"], reverse=True)
    groups = []
    for box in colour:
        for group in groups:
            if box_iou(group[0]["xyxy"], box["xyxy"]) >= LIGHT_GROUP_IOU:
                group.append(box)
                break
        else:
            groups.append([box])
    merged = []
    for group in groups:
        scores = {name: max((box["score"] for box in group if box["label"] == name), default=0.0)
                  for name in (red, green, off)}
        state = ("green" if scores[green] >= rule["green_threshold"] and scores[green] > scores[red]
                 else "red" if scores[red] > 0 else "unknown")
        merged.append({**group[0], "label": PEDESTRIAN_LIGHT, "class_id": rule["class_id"],
                       "light_state": state,
                       "light_scores": {"red": scores[red], "green": scores[green],
                                        "off": scores[off]}})
    return [*(box for box in boxes if box["label"] not in rule["classes"]), *merged]


def mark_front_light(boxes, image_size):
    """Flag the signal straight ahead: the upright light nearest the vertical centre line.

    A `pedestrian light` is preferred over a generic traffic light. Nothing is removed; every light
    gets a boolean `front_light`, and all are False when no upright light exists.
    """
    def upright(box):
        x1, y1, x2, y2 = box["xyxy"]
        return box["label"] in LIGHT_LABELS and (y2 - y1) > (x2 - x1)

    candidates = [index for index, box in enumerate(boxes) if upright(box)]
    pedestrian = [index for index in candidates if boxes[index]["label"] == PEDESTRIAN_LIGHT]
    candidates = pedestrian or candidates
    chosen = min(candidates, key=lambda index: abs(
        (boxes[index]["xyxy"][0] + boxes[index]["xyxy"][2]) / 2 - image_size[0] / 2),
        default=None)
    return [{**box, "front_light": index == chosen} if box["label"] in LIGHT_LABELS else box
            for index, box in enumerate(boxes)]
