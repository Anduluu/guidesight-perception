"""The numbers in README.md, recomputed from the committed predictions."""

import pytest

from evaluation import data, detection, front_lights


def test_test_set_size():
    truth = data.ground_truth()
    assert (len(truth), sum(map(len, truth.values()))) == (56, 781)
    colours = [colour for _, colour, _ in data.front_lights()]
    assert (colours.count("red"), colours.count("green")) == (28, 3)


@pytest.mark.parametrize("name", ["coco", "walk"])
def test_people_within_ten_metres(name):
    person = detection.evaluate(name, near=10)["person"]
    assert person == {"tp": 76, "fp": 6, "fn": 3}


def test_all_objects():
    coco, walk = (detection.evaluate(name)["all"] for name in ("coco", "walk"))
    assert (coco["tp"], coco["fn"]) == (390, 391)
    assert (walk["tp"], walk["fn"]) == (387, 394)


def test_bollard_boxes():
    boxes = [box for row in data.predictions("walk").values() for box in row["full"]]
    assert sum(box["label"] == "bollard" for box in boxes) == 30


def test_front_signals_found():
    assert [front_lights.found(name, roi, 0.5) for name, roi in front_lights.SETUPS] == [
        15, 17, 13, 17]
    assert [front_lights.found(name, roi, 0.3) for name, roi in front_lights.SETUPS] == [
        19, 21, 18, 21]


def test_no_red_signal_is_reported_green():
    for roi in (False, True):
        states = front_lights.states("walk", roi)
        assert states["red", "green"] == 0
        assert sum(states.values()) == 31
    assert states["red", "red"] == 14
