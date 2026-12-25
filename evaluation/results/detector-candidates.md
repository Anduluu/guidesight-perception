# Training-free options (Kaggle T4, 2026-10-27)
Same metric code for all rows (IoU .50:.95, Ultralytics-style matching); absolute values differ slightly from Ultralytics val.
inference ms per frame (Ultralytics predict, batch 1): original 9.74, v1 9.81

| candidate | models | COCO mAP50-95 | COCO walk-classes | ExDark (night) | pole(mendeley) AP50 | stairs(mendeley) | stairs(ood) | bollard(ood) | ped_red | ped_green |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 1 | 0.3947 | 0.4348 | 0.3143 | 0 | 0 | 0 | 0 | 0 | 0 |
| v1 | 1 | 0.3465 | 0.419 | 0.4268 | 0.6023 | 0.6538 | 0.6812 | 0.8236 | 0.5133 | 0.6475 |
| v2r1 | 1 | 0.389 | 0.4289 | 0.3421 | 0.2775 | 0.3212 | 0.3198 | 0.744 | 0.2874 | 0.4195 |
| v2r2 | 1 | 0.3877 | 0.4273 | 0.343 | 0.3086 | 0.3397 | 0.3837 | 0.7414 | 0.3038 | 0.4561 |
| soup_0.3 | 1 | 0.3858 | 0.43 | 0.3628 | 0.294 | 0.4023 | 0.3995 | 0.7448 | 0.1073 | 0.3187 |
| soup_0.5 | 1 | 0.3794 | 0.4312 | 0.3787 | 0.3403 | 0.4269 | 0.4933 | 0.7673 | 0.0941 | 0.3444 |
| soup_0.7 | 1 | 0.371 | 0.4308 | 0.4011 | 0.5072 | 0.4797 | 0.5988 | 0.7913 | 0.2286 | 0.4746 |
| pick_new | 2 | 0.3947 | 0.4348 | 0.3143 | 0.6023 | 0.6538 | 0.6812 | 0.8236 | 0.5133 | 0.6475 |
| pick_new_street | 2 | 0.3948 | 0.4352 | 0.3465 | 0.6023 | 0.6538 | 0.6812 | 0.8236 | 0.5133 | 0.6475 |
| pick_v2new | 2 | 0.3947 | 0.4348 | 0.3143 | 0.3086 | 0.3397 | 0.3837 | 0.7414 | 0.3038 | 0.4561 |

COCO person: original 0.5152, v1 0.4959; ExDark person/bicycle/car/motorcycle: original .369/.371/.385/.285, v1 .436/.507/.507/.346
ImVisible test (crosswalk pick, val-calibrated tau): v1 1/226 red->green, green said green 0.62; v2r2 3/226, 0.42;
soups 0/226 but green said green 0.06-0.16 (colour collapses); light-crop classifier 4/226, 0.61.
pick_new: original for 80 COCO classes + v1 for 7 new classes. pick_new_street: also person/bicycle/car/motorcycle from v1.
