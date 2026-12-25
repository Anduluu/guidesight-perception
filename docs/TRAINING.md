# Training the walking-aid detector

`yolo26n-walk` is YOLO26n with seven extra classes. COCO ids 0 to 79 keep their order.

| Id | Class | Meaning |
|---|---|---|
| 80 | `pole` | Street lights, utility poles, building pillars |
| 81 | `bollard` | Bollards, warning columns, round road blocks |
| 82 | `traffic_cone` | Traffic cones |
| 83 | `stairs` | Outdoor steps |
| 84 to 86 | `ped_red`, `ped_green`, `ped_off` | Pedestrian signal state |

## Data

| Source | Used for |
|---|---|
| COCO 2017, 59k training images | Replay, so that old classes stay in every epoch |
| Mendeley `m68g3h7p87` | Poles, bollards, cones and stairs |
| Two Roboflow sets | Obstacles from other scenes; pedestrian lights |
| ExDark | Night images (non-commercial use only) |
| ImVisible | Pedestrian signals, boxed automatically by the detector |

Images of the same scene stay in the same split, and near-duplicates are grouped first. Otherwise frames
from one video would leak into the test set.

## Steps

1. `expand_head.py` grows the classification head from 80 to 87 outputs. The old outputs are copied, so
   the new model gives the same COCO results before training starts.
2. `train.py` trains two rounds with layers 0 to 9 frozen. Ultralytics' built-in feature distillation
   keeps the features close to the original model. Hue changes are off, because colour is the label for
   lights.
3. The first round labels obstacles that the datasets left unmarked. The second round trains on those too.
4. `evaluate.py`, `soup_eval.py` and `large_eval.py` produce the comparison tables.

The two rounds took about 10 hours on two Kaggle T4 GPUs. The scripts keep their Kaggle paths.

## Reading the light state

Overlapping colour boxes count as one light. The light is `green` only if its best green score is at
least **0.364** and higher than its best red score. Any red box otherwise makes it `red`. Everything else
is `unknown`.

The threshold is the lowest value that kept red-as-green errors within 0.5 % on ImVisible's validation
images (1 of 235). On the test images:

| Threshold | Red read as green | Green read as green |
|---|---|---|
| 0.364 (chosen) | 3 of 226 | 0.42 |
| 0.5 | 1 of 226 | 0.31 |

## Results

| Metric | Original | Fine-tuned |
|---|---|---|
| COCO val2017 mAP50-95 | 0.399 | 0.393 |
| COCO large objects mAP50-95 | 0.586 | 0.569 |
| ExDark mAP50-95 | 0.325 | 0.351 |
| Bollard AP50 | none | 0.75 |
| Pole AP50 | none | 0.30 |
| Stairs AP50, two test sets | none | 0.34 and 0.37 |

The large-object row uses pycocotools; the others use Ultralytics' validation. Raw tables:
[candidates](../evaluation/results/detector-candidates.md) and
[large objects](../evaluation/results/large-objects.md).

The Mendeley test images come from videos with generic frame names, so some scenes may still be shared
with training. Read those scores as optimistic.
