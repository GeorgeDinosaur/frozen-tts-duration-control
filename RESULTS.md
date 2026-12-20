# Results

These results use frozen IndexTTS 2.5, Mandarin text, and AISHELL-3 voice references. CER is automatic character error rate. Intervals below are 95% crossed text–speaker bootstrap intervals. CER contrasts are in percentage points.

## Local duration exchanges at 0.80

| Exchange | Selected minus uniform CER | Same / reversed / zero-involved across seed groups |
| --- | ---: | ---: |
| 4 frames | -0.30 [-1.80, +0.00] | 3 / 1 / 12 |
| 8 frames | +0.28 [-0.61, +1.55] | 1 / 1 / 14 |
| 16 frames | +0.14 [-0.60, +0.84] | 1 / 2 / 13 |

Four frames use the historical pilot cohort of 16 text–speaker pairs. The table re-scores its original selections using the normalized metric. Eight and sixteen frames use the development cohort of 16 pairs and separate selection and confirmation seed groups. The original pilot retained its NO-GO decision. The proposed sensitivity-prediction study was not evaluated.

## Global compression on the development set

| Requested duration ratio | Normalized CER | CER change vs. natural | WeSpeaker cosine | Stable phrase asymmetry |
| --- | ---: | ---: | ---: | ---: |
| 1.00 | 6.11% | Reference | 0.805 | 0/16 |
| 0.90 | 5.28% | -0.83 [-4.24, +1.12] | 0.802 | 0/16 |
| 0.80 | 4.58% | -1.53 [-4.40, +0.28] | 0.768 | 1/16 |
| 0.70 | 6.25% | +0.14 [-0.81, +1.46] | 0.746 | 3/16 |
| 0.60 | 5.28% | -0.83 [-3.93, +0.72] | 0.694 | 4/16 |
| 0.50 | 7.50% | +1.39 [-1.64, +5.08] | 0.629 | 3/16 |
| 0.40 | 12.50% | +6.39 [+2.56, +10.53] | 0.550 | 5/16 |

All 224 observations reached their sample-count targets before correction. At 0.40, five pairs showed a consistent nonzero direction across seeds, below the eight-pair requirement for testing an exchange. The 0.40 result measures global compression. There are no observed local-exchange outcomes at that ratio.

## Matched-duration executors on the held-out set

| Executor at 0.80 | Original CER | Normalized CER | WeSpeaker cosine | Raw duration MAE (ms) | Marginal / full synthesis (s) | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S2M | 34.24% | 9.51% | 0.796 | 0.00 | 1.013 / 4.486 | 0/96 |
| Rubber Band | 35.02% | 9.56% | 0.776 | 0.00 | 0.055 / 4.553 | 0/96 |
| FFmpeg atempo | 35.06% | 8.55% | 0.779 | 19.66 | 0.042 / 4.540 | 0/96 |
| Post + atempo | 35.06% | 9.33% | 0.793 | 18.99 | 0.042 / 3.291 | 1/96 |

The prespecified S2M-minus-Rubber Band contrast at 0.80 is **-0.05 [-3.19, +3.30] percentage points**. The interval includes zero and effects of practical interest in both directions. Both executors reached exact sample counts before correction across the tested ratios. Marginal times start with the input to the executor ready; full synthesis includes input generation with resident models.

The full matrix includes 1,904 planned conditions across 96 held-out text–speaker pairs and a second seed on a 16-pair subset. It retains eight failures due to missed boundaries in the post-segmentation path. Speaker cosine measures an embedding similarity proxy. Human listening judgments remain uncollected.

See the [paper](paper/main.pdf) for the full matrix and methodological details. The [summary JSON](evidence/summary.json) includes all compression ratios, contrasts, and metrics. Follow the [replay instructions](README.md#reproduce-the-paper-results-on-cpu) to regenerate the figures and main table.
