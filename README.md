# GuideSight perception

The street detector, traffic-light logic and evaluation behind **GuideSight**, a phone-based walking
assistant for blind and low-vision people, built by a student team at NUS-ISS in 2026.

A standard detector knows people and cars. It does not know bollards, poles or stairs, and it cannot
say whether a pedestrian light is red. This repository adds both without making the detector much worse
at what it already does, and measures the result on street photos I took in Singapore.

- **87 classes from 80:** poles, bollards, traffic cones, stairs and three pedestrian-light states.
- **Little forgotten:** COCO mAP goes from 0.399 to 0.393 after fine-tuning.
- **Cautious about green:** 3 of 226 red lights were read as green on a public test set, and 0 of 28 in
  my photos. The price is that many green lights are reported as "unknown".

> **My part.** I built what is in this repository: the fine-tuning, the traffic-light logic, the test
> set, the evaluation and the scene description. The app, tracking, collision warnings, distance
> estimation, GPU acceleration, navigation and speech were built by my teammates and are not included.
> See [Scope](#scope).

> **Not a safety device.** It never tells the user that it is safe to cross.

## Architecture

```mermaid
flowchart LR
  P["Camera frame"] --> A["Detector<br/>full frame"]
  P --> B["Detector<br/>top-centre crop"]
  A --> M["Merge<br/>crop adds lights only"]
  B --> M
  M --> S["One state per light<br/>red, green, unknown"]
  S --> F["Mark the light<br/>straight ahead"]
  F --> T["Team system<br/>distance, risk, speech"]
  T -. "on request" .-> V["Scene description<br/>Qwen-VL"]
```

The second look covers the middle 40 % of the width and the top 55 % of the height, where the signal
ahead usually is. A distant light keeps more pixels in the crop than in the scaled-down full frame.

## Fine-tuning without forgetting

```mermaid
flowchart LR
  O["YOLO26n<br/>80 classes"] --> H["Expand head to 87<br/>old outputs unchanged"]
  H --> R["Train two rounds<br/>layers 0 to 9 frozen"]
  C["59k COCO images"] --> R
  N["Obstacle, night and<br/>signal datasets"] --> R
  O -. "distillation" .-> R
  R --> W["yolo26n-walk"]
```

I compared four ways of adding the classes. All rows use the same scoring code on the same held-out
data.

| Approach | COCO mAP | COCO large objects | Night (ExDark) | Bollard AP50 | Red read as green | Green read as green |
|---|---|---|---|---|---|---|
| Original model | 0.395 | 0.586 | 0.314 | none | none | none |
| Fine-tune everything | 0.347 | 0.493 | **0.427** | **0.82** | **1 of 226** | **0.62** |
| Average the weights (0.7) | 0.371 | not measured | 0.401 | 0.79 | 0 of 226 | 0.06 to 0.16 |
| Run both models | **0.395** | **0.586** | 0.314 | 0.82 | 1 of 226 | 0.62 |
| **Freeze, distil and replay (chosen)** | 0.388 | 0.569 | 0.343 | 0.74 | 3 of 226 | 0.42 |

Fine-tuning everything looked best on the new classes, but it lost 0.093 on large objects, which are the
near ones a walking user meets first. Averaging the weights almost never reported green. Running both
models costs a second model on every frame. The chosen version keeps most of the original ability in one
model, and gives up some accuracy on the new classes.

The headline 0.399 and 0.393 come from Ultralytics' own validation, which scores slightly higher than the
code used for this table. Poles and stairs remain weak, with AP50 between 0.30 and 0.37.

## Results on Singapore streets

57 photos, mostly at night, never used for training. 56 of them are labelled, with 781 objects and 31
pedestrian signals straight ahead.

| | Original model | Fine-tuned model |
|---|---|---|
| People within about 10 m: recall | 0.96 | 0.96 |
| People within about 10 m: precision | 0.93 | 0.93 |
| All seven labelled classes: recall | 0.50 | 0.50 |
| Bollards | not a class | 28 of 30 detections correct |

Most missed objects are small and far away. The bollard figure is precision, checked by eye: missed
bollards were not counted.

### Finding the signal ahead

![Signals found by each model, with and without the second look](docs/img/front-signals.png)

The second look adds two signals for the original model and four for the fine-tuned one. **Fine-tuning
did not help to find more signals.** What it adds is the colour:

| 28 red signals, fine-tuned model | Red | Unknown | Missed | Green |
|---|---|---|---|---|
| Full frame only | 11 | 6 | 11 | **0** |
| With second look | 14 | 5 | 9 | **0** |

The three green signals in the photos were missed or reported as unknown, so this set says nothing about
recognising green.

> **Correction.** The team report gives 0, 16 and 18 of 31 signals for successive versions. Those runs
> used different matching rules, so they cannot be compared. The chart above applies one rule
> (IoU 0.5) to every setup.

## Other findings

- **95 % accuracy for the wrong reason.** A classifier that saw the whole image scored 95 %, but it called
  the light green whenever people were crossing. I replaced it with one that sees only the light.
  [Details](docs/LIGHT-STUDY.md).
- **A language model must not judge a crossing.** In 57 answers to "Can I cross now?", Qwen-VL never said
  it was safe. It did describe signals that were not the pedestrian light, so it is used for general
  description only. [Details](docs/SCENE-DESCRIPTION.md).

## Check the numbers

No GPU, model or photo is needed. The labels and raw detections are in the repository, and the tests
recompute the Singapore results from them.

```bash
pip install pytest pillow python-dotenv
pytest
python -m evaluation.detection walk --near 10
python -m evaluation.front_lights
```

To run the detector on your own photos, named `sg-*.jpg`:

```bash
pip install -r requirements.txt
python -m evaluation.predict yolo26n.pt photos/ evaluation/predictions/mine.jsonl
```

## Not included

- **Fine-tuned weights.** They build on AGPL-3.0 weights and partly on ExDark, which allows
  non-commercial use only. The [manifest](models/yolo26n-walk.json) records their hash and metrics, and
  [`training/`](training) has the scripts.
- **Street photos.** People in them can be recognised. Only sizes, labels and detections are published.

## Limits

- The Singapore set is small, comes from one neighbourhood, and was compressed by a chat app.
- One person labelled it, starting from boxes proposed by another detector and from machine-drafted
  signal labels, then correcting them by hand.
- "Within 10 m" is estimated from object height and an assumed camera angle. It was not measured.
- Light colour was calibrated on one city, Shanghai, and is judged from a single frame.
- The second look runs the detector twice. On a Colab T4, detection rose from 23 to 53 ms per image. In
  the team's live app it is an option and is off by default.

## Where to look

| Path | What it holds |
|---|---|
| `guidesight/` | Model profiles, light logic, scene description |
| `training/` | Data preparation, head expansion, training and scoring, as run on Kaggle |
| `light_study/` | Traffic-light experiments, as run on Colab and Kaggle |
| `evaluation/` | Labels, detections, metrics and result tables |
| [`docs/TRAINING.md`](docs/TRAINING.md) | How the detector was trained |
| [`docs/LIGHT-STUDY.md`](docs/LIGHT-STUDY.md) | How the light state was chosen |
| [`docs/SCENE-DESCRIPTION.md`](docs/SCENE-DESCRIPTION.md) | Prompt rules and test results |

## Scope

This is my own part of a team repository, extracted so that it runs alone. The experiment scripts are
kept as they ran, and some of those in `light_study/` load the team's backend. The light logic lost its PyTorch dependency, the messages and documents were rewritten
in English, and the evaluation scripts were reorganised around one prediction file. AI coding assistants
were used during development.

Licensed under [AGPL-3.0](LICENSE), like the Ultralytics models and library it builds on.
