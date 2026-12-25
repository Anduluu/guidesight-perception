"""Detector profiles and the pedestrian-light rule on committed manifests and synthetic boxes."""

import copy

import pytest

from guidesight import detection_model, lights

WALK = detection_model.read_manifest("yolo26n-walk")
COCO = detection_model.read_manifest("yolo26n")
RULE = detection_model.light_rule(WALK)


def box(label, score, xyxy=(10, 10, 20, 40), class_id=0):
    return {"xyxy": list(xyxy), "score": score, "class_id": class_id, "label": label}


def test_model_selection():
    assert detection_model.selected_model({}) == "yolo26n-walk"
    assert detection_model.selected_model({"GUIDESIGHT_MODEL": " "}) == "yolo26n-walk"
    assert detection_model.selected_model({"GUIDESIGHT_MODEL": "yolo26n"}) == "yolo26n"
    with pytest.raises(ValueError):
        detection_model.selected_model({"GUIDESIGHT_MODEL": "yolo26s"})


def test_manifests():
    assert detection_model.light_rule(COCO) is None
    assert RULE["classes"] == ("ped_red", "ped_green", "ped_off")
    assert (RULE["green_threshold"], RULE["class_confidence"]) == (0.364, 0.05)
    assert WALK["names"][RULE["class_id"]] == "ped_red"
    assert WALK["names"][:80] == COCO["names"]


def test_changed_manifests_are_refused():
    short, moved, rule = (copy.deepcopy(WALK) for _ in range(3))
    short["names"] = short["names"][:86]
    moved["names"][0], moved["names"][1] = moved["names"][1], moved["names"][0]
    rule["pedestrian_lights"]["green_threshold"] = 1.5
    for manifest in (short, moved, rule, dict(COCO, model="yolo26s")):
        with pytest.raises(ValueError):
            detection_model.validate_manifest(manifest)


@pytest.mark.parametrize(("boxes", "state"), [
    ([box("ped_green", 0.40)], "green"),
    ([box("ped_green", 0.30)], "unknown"),
    ([box("ped_red", 0.06)], "red"),
    ([box("ped_off", 0.50)], "unknown"),
    ([box("ped_green", 0.50), box("ped_red", 0.55)], "red"),
    ([box("ped_green", 0.30), box("ped_red", 0.06)], "red"),
])
def test_light_state(boxes, state):
    (light,) = lights.pedestrian_lights(boxes, RULE)
    assert (light["label"], light["light_state"]) == (lights.PEDESTRIAN_LIGHT, state)
    assert light["class_id"] == RULE["class_id"]


def test_coco_boxes_have_no_colour():
    boxes = [box("traffic light", 0.5)]
    assert lights.pedestrian_lights(boxes, None) is boxes


def test_overlapping_colours_are_one_lamp():
    person = box("person", 0.9, (0, 0, 5, 5))
    merged = lights.pedestrian_lights(
        [person, box("ped_red", 0.2, (10, 10, 20, 40)), box("ped_green", 0.7, (11, 11, 21, 41)),
         box("ped_green", 0.8, (60, 10, 70, 40))], RULE)
    assert merged[0] == person
    assert [light["light_state"] for light in merged[1:]] == ["green", "green"]
    assert merged[2]["xyxy"] == [11, 11, 21, 41]
    assert merged[2]["light_scores"] == {"red": 0.2, "green": 0.7, "off": 0.0}


def test_front_light_prefers_pedestrian_signals():
    boxes = lights.pedestrian_lights([box("ped_red", 0.3, (20, 10, 30, 40)),
                                      box("traffic light", 0.9, (45, 10, 55, 40))], RULE)
    marked = {item["label"]: item["front_light"]
              for item in lights.mark_front_light(boxes, (100, 100))}
    assert marked == {lights.PEDESTRIAN_LIGHT: True, "traffic light": False}


def test_front_light_ignores_horizontal_lights():
    (light,) = lights.mark_front_light([box("traffic light", 0.9, (10, 10, 60, 20))], (100, 100))
    assert light["front_light"] is False


def test_roi_adds_lights_only():
    full = [box("person", 0.9), box("traffic light", 0.3, (10, 10, 20, 40), 9)]
    roi = [box("person", 0.8, (50, 50, 60, 90)),
           box("traffic light", 0.6, (10, 10, 20, 41), 9),   # same lamp, better score
           box("traffic light", 0.4, (70, 10, 80, 40), 9)]   # new lamp
    merged = lights.merge_boxes(full, roi)
    assert [(item["label"], item["score"]) for item in merged] == [
        ("person", 0.9), ("traffic light", 0.6), ("traffic light", 0.4)]
    assert lights.merge_boxes(full, []) is full


def test_roi_crop_region():
    Image = pytest.importorskip("PIL.Image")
    crop, x, y = lights.roi_crop(Image.new("RGB", (1000, 600)))
    assert (crop.size, x, y) == ((400, 330), 300, 0)
    assert lights.roi_crop(Image.new("RGB", (2, 0))) is None
