# Reading pedestrian lights

This study came before the fine-tuned detector. It uses the public ImVisible dataset from Shanghai. Its
classifier was replaced in the final system by the detector's own light classes.

## A second look finds more lights

| 739 test images | Recall, images with a signal | False alarms, images without |
|---|---|---|
| Traffic-light threshold 0.12 | 0.84 | 6 of 54 |
| With a second pass on the top-centre crop | **0.93** | 9 of 54 |

ImVisible has no boxes around lights. An image counts as found if any traffic light is detected, even a
vehicle signal, so both rows are optimistic.

## Three ways to read the state

| Method | Red read as green | Green read as green | Decision |
|---|---|---|---|
| Colour rules (HSV) | 3 to 14 of 226 | | Too coarse; accuracy 0.55 to 0.62 |
| Classifier on the whole image | 2 of 226 | 0.97 | Rejected, see below |
| Classifier on the light only | 4 of 226 | 0.61 | Chosen at this stage |

**The best score was a shortcut.** The whole-image classifier reached 95 % accuracy. When I looked at its
mistakes, a red light was called green whenever people were crossing: it was reading the crowd. For a
blind user that is the worst failure, because people also cross on red. The light-only classifier scores
lower and cannot make this mistake.

## Training without drawing boxes

ImVisible marks the line of each crossing and the state of its signal. I ran the detector, chose the light
above the far end of that line, and gave it the image's state. Crops whose colour strongly disagreed were
dropped. This produced 2,788 training and 694 validation crops.

## Choosing the threshold

| Threshold for green | 0.5 | 0.7 | 0.8 | 0.9 | **0.95** |
|---|---|---|---|---|---|
| Red read as green, of 226 | 25 | 19 | 15 | 6 | **4** |
| Green read as green | 0.74 | 0.69 | 0.67 | 0.64 | **0.61** |

A missed green costs the user one more cycle of waiting. A false green can cost far more.

**Cleaner labels made it worse.** I retrained only on crops where the colour rule agreed with the label.
Validation looked perfect, with 0 of 169 errors, but it had been filtered by the same rule. On the test
set the errors doubled from 4 to 8.

## Limits

- Choosing the light uses ImVisible's crossing line, which a phone does not have. Real results will be
  lower.
- One dataset, one city, single frames.

Full curves and timing are in [`evaluation/results/`](../evaluation/results).
