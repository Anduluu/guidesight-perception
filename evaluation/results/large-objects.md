# COCO val2017 large objects (area > 96^2, near), pycocotools, Kaggle T4 2026-10-27
| model | mAP all | mAP large |
|---|---|---|
| original | 0.4032 | 0.5861 |
| v1 | 0.3531 | 0.4931 |
| v2r2 | 0.3958 | 0.5688 |

LARGE AP change vs original (v1 / v2): person -0.041/-0.011, bicycle -0.018/-0.024, car -0.044/-0.022,
motorcycle -0.016/-0.008, bus -0.035/+0.006, truck -0.058/-0.009, traffic light -0.080/+0.006, fire hydrant -0.015/-0.016,
stop sign -0.018/-0.011, parking meter -0.038/+0.003, bench -0.041/-0.003, dog -0.118/-0.027, cat -0.150/-0.009,
suitcase -0.210/-0.035, chair -0.095/+0.003, potted plant -0.055/-0.023, dining table -0.066/-0.008, umbrella -0.091/-0.006,
backpack -0.092/-0.015, handbag -0.035/-0.008, skateboard -0.224/-0.020.
Mean over 21 walking classes, LARGE: v1 -0.073, v2 -0.011.
