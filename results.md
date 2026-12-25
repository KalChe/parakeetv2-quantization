# Results

100 LJSpeech clips on an i7 laptop CPU. WER counts punctuation as mistakes.

| Run | Model | Size (MB) | WER (%) | CER (%) | Seconds per clip |
|---|---|---|---|---|---|
| 1 | FP32 | 2396 | 11.06 | 3.83 | 1.02 |
| 1 | PTQ INT8 | 872 | 11.30 | 3.74 | 1.77 |
| 1 | SmoothQuant INT8 (0 layers smoothed) | 872 | 11.30 | 3.74 | 2.42 |
| 2 | FP32 | 2396 | 11.10 | 3.28 | 1.98 |
| 2 | OpenVINO INT8, performance | 626 | 11.33 | 2.72 | 0.54 |
| 2 | OpenVINO INT8, mixed | 626 | 11.53 | 2.66 | 1.31 |
| 3 | FP32 | 2396 | 11.10 | 3.28 | 2.99 |
| 3 | PTQ INT8 | 872 | 11.53 | 3.98 | 2.69 |
| 3 | SmoothQuant INT8 (72 layers smoothed) | 872 | 11.55 | 3.59 | 2.20 |

Times are only comparable within a run. Run 3 ran all three models at the same time.

Run 1 was measured before SmoothQuant had activation scales, so it smoothed nothing. Run 3 is the working version, with scales from 32 clips outside the test (`CALIBRATION_SAMPLES=32`). It scores the same WER as plain INT8.
