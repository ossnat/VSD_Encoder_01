# Smaller fit masks (experiment, 21/12/2026)

Question: the current fit mask (hull at r ≥ 0.80) covers the evoked responses well at the top but reaches far below
them. Which smaller mask keeps the responses and drops the rest? Nothing in the pipeline was changed.

Data: 201118a blood-vessel alignment, 270618b excluded, window 35–46 (same as the readouts). Scores on the 12 shapes.

```
scripts/py experiments/hull_revised/load_trials.py      # cache/trials.npz (1370 trials, 19 stimuli)
scripts/py experiments/hull_revised/compare_masks.py    # results/, masks/
```

Check: rebuilding the 0.80 hull from the cache gives the mask in use pixel for pixel, and its pixel-r ceiling (0.293)
equals the one the readout runs report.

## Candidates

| mask | how | px (∩ LUT) | ceiling pixel r (trials) | ceiling trial r | ceiling mean-map r | ceiling pixel r (stimuli) | coverage mean | coverage worst |
|---|---|---|---|---|---|---|---|---|
| hull 0.80 (current) | across-condition r, cleaned hull | 3184 | 0.29 | 0.45 | 0.93 | 0.89 | 0.94 | 0.78 |
| hull 0.85 | same, stricter | 2921 | 0.31 | 0.46 | 0.94 | 0.90 | 0.93 | 0.75 |
| hull 0.90 | same, stricter | 2672 | 0.31 | 0.48 | 0.94 | 0.90 | 0.91 | 0.70 |
| Schira footprint +8 px | union of the 12 shapes' footprints | 1700 | 0.41 | 0.46 | 0.94 | 0.96 | 0.85 | 0.55 |
| reliability, strength out | hull r after removing each stimulus's overall strength | 3033 | 0.30 | 0.46 | 0.93 | 0.90 | 0.94 | 0.77 |
| **activation 0.4** | union of the shapes' strong responses (odd trials) | 2366 | 0.35 | 0.44 | 0.93 | 0.93 | **0.97** | **0.92** |

Coverage: per shape, the share of its strong response (even trials, ≥ 50% of its 99th percentile) inside the mask;
worst shape is the point 0.05 for every mask.

## Findings

- **Raising the hull threshold shrinks it everywhere,** not only at the bottom (as expected): 0.90 loses the left end
  of the triangle and of the vertical bar (coverage 92% and 84%) while still reaching well below the responses.
- **The hull is wide at the bottom because of a reliable band below the activity** (partly a weak negative stripe).
  Removing each stimulus's overall strength does not change that: the remaining differences between stimuli are reliable
  over ~70% of the field. Likely a session effect: each stimulus comes from different sessions (the letters, all from
  one day, 20/11, sessions a/c/d, are the main component across stimuli). So "reliable across stimuli" is not a good way to find the
  responding area.
- **The Schira footprint +8 px has the best ceilings** (only strongly driven pixels) but misses responses: the left
  end of the vertical bar, parts of the larger shapes, and nearly half of the point 0.05. It also builds Schira's errors
  into the fit.
- **The activation mask fits the responses best:** 26% smaller than the current hull within the model's pixels, keeps
  97% of every shape's strong response (≥ 92% for the worst shape, on held-out even trials), and raises the pixel-r
  ceiling from 0.29 to 0.35. No Schira; the margin for fixation jitter is already in the data (trial averages).
  Caveat: it is defined from the 12 shapes that are also scored (odd trials only); in leave-one-stimulus-out the held-out
  shape's own response helps define the mask. The current hull has the same issue (it uses all 19 stimuli).

Figures: `results/masks_responses.png`, `results/masks_overview.png`. Masks: `masks/*.npy` (∩ LUT).

## C+1 fitted on the activation mask (21/12)

Run `…/anchor-201118a/global__shapes-no1.9-actmask` (+ `mean_map__shapes-no1.9-actmask` for the fair intercept);
2292 fit pixels (2366 minus 74 not finite in every trial). `compare_c1.py` → `results/c1_*`. Fair intercept.

| fit on | scored on | px | pixel r (trials) | trial r | mean-map r | pixel r (stimuli) |
|---|---|---|---|---|---|---|
| hull 0.80 | shared | 2122 | 0.132 | 0.321 | 0.661 | 0.076 |
| activation | shared | 2122 | 0.124 | 0.322 | 0.666 | 0.059 |
| hull 0.80 | own | 3184 | 0.056 | 0.352 | 0.732 | −0.098 |
| activation | own | 2292 | 0.114 | 0.317 | 0.666 | 0.046 |

Ceiling of pixel r (trials) on the shared pixels: 0.37.

- **On the same pixels, fitting on the smaller mask changes almost nothing** (summary scores within 0.02, mixed signs; per
  stimulus: triangle 0.71 → 0.65, vertical bar 0.54 → 0.53, most others +0.01–0.04). C+1 has one weight per channel
  shared by all pixels, so which pixels it is fitted on hardly matters.
- **The better "own pixels" numbers (pixel r 0.06 → 0.11) come from scoring, not fitting:** the activation mask drops
  pixels where single trials are mostly noise. So the mask choice matters mainly for what is reported, and for
  readouts with per-pixel parameters (gain, pixel-wise, full linear map), which were not tested.

## All readouts on the activation mask (21/12)

`fit_mask_effect.py` → `results/fit_mask_effect.csv`: every readout fitted on both masks, scored on the 2122 shared
pixels. Fits agree within 0.02 (full linear map identical: it fits each pixel on its own). Binning and the five-group
scores: `binning/`. Full write-up with noise ceilings: `report/hull_binning_report.pdf`.

## Not done

- Activation threshold 0.3–0.5 (2645–2094 px; coverage 0.98–0.96) and the left-hand tail of the mask.
- 4×4 binning.
