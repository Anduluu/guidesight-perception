"""Detector profiles and the pedestrian-light rule each one declares.

Two profiles are admitted: the original COCO `yolo26n` (80 classes) and the fine-tuned
`yolo26n-walk` (87 classes, the default). Each has a JSON manifest that pins its class names,
weight hash and, for the walk model, the calibrated colour rule. Nothing here imports Torch.
"""

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "yolo26n"
WALK = "yolo26n-walk"
PROFILES = {
    ORIGINAL: ("models/yolo26n.pt", "models/yolo26n.json", 80),
    WALK: ("models/yolo26n-walk.pt", "models/yolo26n-walk.json", 87),
}


def selected_model(environ=None):
    """Return the profile named by GUIDESIGHT_MODEL; blank means the walk model.

    An unknown name fails instead of falling back, so a typo can never silently change the model.
    """
    environment = os.environ if environ is None else environ
    name = environment.get("GUIDESIGHT_MODEL", "").strip() or WALK
    if name not in PROFILES:
        raise ValueError(f"Unknown GUIDESIGHT_MODEL {name!r}; expected one of {sorted(PROFILES)}")
    return name


def model_files(name=None):
    """Return the (weights, manifest) paths of a profile. Existence is not checked here."""
    weights, manifest, _ = PROFILES[selected_model() if name is None else name]
    return ROOT / weights, ROOT / manifest


def read_manifest(name=None):
    """Load and validate a profile's manifest."""
    return validate_manifest(json.loads(model_files(name)[1].read_text(encoding="utf-8")))


def validate_manifest(manifest):
    """Return the manifest if its identity is consistent, otherwise raise ValueError.

    Checks the model name, the class count and uniqueness, the 64-hex weight hash and the build
    version. The walk model must also keep COCO ids 0-79 in order and declare its colour rule.
    """
    model = manifest.get("model")
    names = manifest.get("names")
    if (model not in PROFILES or not isinstance(names, list) or len(names) != PROFILES[model][2]
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
            or not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("source_sha256", "")))
            or not isinstance(manifest.get("build", {}).get("ultralytics"), str)):
        raise ValueError("Detection-model manifest identity is invalid")
    if model == WALK:
        original = json.loads((ROOT / PROFILES[ORIGINAL][1]).read_text(encoding="utf-8"))["names"]
        if names[:80] != original:
            raise ValueError("Walk model must keep the 80 COCO class ids and names")
        light_rule(manifest)
    return manifest


def light_rule(manifest):
    """Return the pedestrian-light colour rule of a manifest, or None for the COCO model.

    `class_confidence` is the decode threshold of the colour classes (the operating point used for
    calibration) and `class_id` the red id, which every merged light box carries.
    """
    rule = manifest.get("pedestrian_lights")
    if rule is None:
        return None
    classes = tuple(rule.get("classes", ()))
    threshold = rule.get("green_threshold")
    confidence = rule.get("class_confidence")
    if (len(classes) != 3 or any(name not in manifest["names"] for name in classes)
            or type(threshold) is not float or not 0 < threshold < 1
            or type(confidence) is not float or not 0 < confidence <= 0.25):
        raise ValueError("Pedestrian-light rule is invalid")
    return {"classes": classes, "green_threshold": threshold, "class_confidence": confidence,
            "class_id": manifest["names"].index(classes[0])}
