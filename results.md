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

Times are only comparable within a run.
