# k×k binning at scoring time (experiment, 21/12/2026)

Meeting 20/12: per-pixel evaluation is too noisy, use 4×4 binning for the correlation checks. Here C+1 (fair intercept)
and the average-map baseline are scored after averaging data and predictions within k×k blocks (k = 1–4); a block is
kept if ≥ half its pixels are fit pixels. **No refit.** Two fit masks: current hull (r ≥ 0.80) and the activation mask
(`../README.md`).

    scripts/py experiments/hull_revised/binning/bin_scores.py     # results/bin_scores.{csv,png}, results/pixel_r_maps.png

## C+1, score (noise ceiling)

| mask | bin | units | pixel r (trials) | trial r | mean-map r | pixel r (stimuli) |
|---|---|---|---|---|---|---|
| hull 0.80 | 1×1 | 3184 | 0.06 (0.29) | 0.35 (0.45) | 0.73 (0.93) | −0.10 (0.89) |
| hull 0.80 | 2×2 | 813 | 0.06 (0.31) | 0.38 (0.48) | 0.75 (0.94) | −0.09 (0.90) |
| hull 0.80 | 3×3 | 354 | 0.07 (0.32) | 0.42 (0.51) | 0.77 (0.95) | −0.08 (0.91) |
| hull 0.80 | 4×4 | 200 | 0.07 (0.33) | 0.44 (0.53) | 0.79 (0.96) | −0.07 (0.92) |
| activation | 1×1 | 2292 | 0.11 (0.35) | 0.32 (0.44) | 0.67 (0.93) | 0.05 (0.93) |
| activation | 2×2 | 588 | 0.12 (0.36) | 0.35 (0.47) | 0.69 (0.94) | 0.05 (0.94) |
| activation | 3×3 | 257 | 0.13 (0.38) | 0.37 (0.50) | 0.70 (0.95) | 0.07 (0.94) |
| activation | 4×4 | 147 | 0.14 (0.39) | 0.38 (0.51) | 0.71 (0.95) | 0.09 (0.94) |

Average map (no image), 1×1 → 4×4: trial r 0.35 → 0.42 (hull), 0.30 → 0.34 (activation); pixel r (trials) stays
negative (−0.26 → −0.29; −0.31 → −0.34).

## Findings

- **Binning helps little.** 4×4 averages 16 pixels, yet the pixel-r ceiling rises only 0.29 → 0.33 (hull) and
  0.35 → 0.39 (activation). With independent noise per pixel it would rise far more. So most trial-to-trial noise is
  shared by neighbouring pixels (spatially smooth: vessel pulsation, heartbeat/breathing, global fluctuations), and
  averaging neighbours does not remove it.
- **C+1 rises with the ceiling, a bit faster:** pixel r 0.06 → 0.07 (hull), 0.11 → 0.14 (activation); trial r
  0.35 → 0.44 (hull). The share of the ceiling barely moves (hull 19% → 22%, activation 33% → 37%).
- **The baseline rises too:** on the hull, the average map's trial r goes 0.35 → 0.42, so the gap to C+1 stays small.
- **The mask matters more than the binning:** the activation mask at 1×1 (0.11) already beats the hull at 4×4 (0.07).
- Binning is a scoring choice: it makes per-unit maps smoother and easier to read, not the model better.

## All readouts (21/12)

Same scoring for gain, full linear map and pixel-wise (gain on the activation mask still running). Within one mask all
models are scored on the same pixels/blocks; between masks the pixel sets differ. Hull, 1×1 → 4×4:

| readout | pixel r (trials) | trial r | mean-map r | pixel r (stimuli) |
|---|---|---|---|---|
| gain | 0.02 → 0.03 | 0.36 → 0.45 | 0.78 → 0.83 | −0.17 → −0.14 |
| C+1 | 0.06 → 0.07 | 0.35 → 0.44 | 0.73 → 0.79 | −0.10 → −0.07 |
| full linear map | 0.11 → 0.14 | 0.28 → 0.37 | 0.65 → 0.72 | 0.22 → 0.28 |
| pixel-wise | 0.03 → 0.04 | 0.24 → 0.37 | 0.54 → 0.69 | −0.12 → −0.12 |
| average map (no image) | −0.26 → −0.29 | 0.35 → 0.42 | 0.74 → 0.78 | −0.74 → −0.73 |
| ceiling | 0.29 → 0.33 | 0.45 → 0.53 | 0.93 → 0.96 | 0.89 → 0.92 |

Activation mask, full linear map: pixel r (trials) 0.14 → 0.17, pixel r (stimuli) 0.25 → 0.27.

- **Binning does not change the ranking.** All readouts gain about the same small amount; pixel-wise gains most on
  the spatial scores (trial r 0.24 → 0.37), because averaging smooths its speckled maps.
- **Gain is best only on the spatial-pattern scores, and only just above the average map** (4×4 trial r 0.45 vs
  0.42, mean-map r 0.83 vs 0.78). On the per-pixel scores it is the weakest model: it predicts the common response
  shape well, not what differs between stimuli.
- **The full linear map is the only readout that predicts stimulus-specific variation per pixel** (pixel r across
  stimuli 0.22–0.28, the others ≤ 0.09), and it benefits from the activation mask (pixel r trials 0.11 → 0.14 at 1×1).

## Balanced over the 5 shape groups (points, circles, triangle, vertical bar, horizontal bar)

Per-stimulus trial r and mean-map r, averaged within each group of script 43, then over the groups
(`results/bin_scores_balanced.png`; per group in `bin_scores.csv`). 1×1 → 4×4:

| readout | mean-map r, hull | mean-map r, activation | trial r, hull | trial r, activation |
|---|---|---|---|---|
| gain | 0.74 → 0.79 | (running) | 0.34 → 0.43 | (running) |
| C+1 | 0.72 → 0.77 | 0.63 → 0.67 | 0.33 → 0.42 | 0.29 → 0.36 |
| full linear map | 0.66 → 0.71 | 0.53 → 0.56 | 0.29 → 0.37 | 0.24 → 0.29 |
| pixel-wise | 0.45 → 0.64 | 0.39 → 0.52 | 0.20 → 0.34 | 0.18 → 0.27 |
| average map | 0.68 → 0.71 | 0.52 → 0.52 | 0.31 → 0.38 | 0.24 → 0.28 |
| ceiling | 0.94 → 0.96 | 0.93 → 0.95 | | |

- **Gain is the best readout when the five groups count equally** (hull 4×4: 0.79 vs C+1 0.77, average map 0.71).
  Per group (hull, 1×1, mean-map r): gain leads on points (0.77), circles (0.82), vertical bar (0.71); the full linear
  map on the triangle (0.84) and horizontal bar (0.69); gain is weakest on the horizontal bar (0.59).
- **Binning lifts everything by 0.03–0.05** (pixel-wise by up to 0.19) and keeps the order.
- **On the activation mask the average map is much weaker** (0.52 vs 0.68): the shared blob outside the responding
  area, which the baseline gets for free, is gone. So the models' lead over "no image" is clearer there (C+1: +0.11
  vs +0.04 on the hull), even though all absolute scores are lower. The pixel sets differ, so compare readouts within
  a mask, not across masks.

## Pixel-wise with tied weights (21/12)

Script 35 `--tie-bins k` (`fit_local_tied`): each pixel keeps its own Schira-warped features and its own prediction;
the channel weights are shared within each k×k block. Activation mask; runs `local__shapes-no1.9-actmask-tie{2,4}`;
scores `tied_scores.py` → `results/tied_scores.csv`. Scored unbinned (1×1); mean-map r and trial r balanced over the 5 groups:

| readout | mean-map r | trial r | pixel r (trials) | pixel r (stimuli) |
|---|---|---|---|---|
| pixel-wise | 0.39 | 0.18 | 0.07 | −0.03 |
| pixel-wise, tied 2×2 | 0.46 | 0.21 | 0.08 | −0.02 |
| pixel-wise, tied 4×4 | 0.55 | 0.25 | 0.07 | −0.03 |
| C+1 (all pixels tied) | 0.63 | 0.29 | 0.11 | 0.05 |
| gain | **0.67** | **0.31** | 0.07 | −0.01 |
| average map | 0.52 | 0.24 | −0.31 | −0.79 |
| noise ceiling | 0.93 | 0.43 | 0.35 | 0.93 |

(pixel r columns are not balanced: they are per pixel over all trials.) Tying helps the overall pattern a lot
(triangle mean-map r 0.11 → 0.40 → 0.52) and the chosen penalty rises (median 1e3 → 1e4, partly 1e5): the plain
pixel-wise model overfits. But it gives no stimulus-specific pixel r: the more weights are shared, the closer the model
gets to C+1, and the best is full sharing (gain). So the missing stimulus-specific part is not a too-many-weights
problem; the next test is on the feature side (pooled features: full binning or a neighbourhood readout).
