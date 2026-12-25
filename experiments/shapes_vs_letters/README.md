# Shapes vs letters (21/12/2026)

One fold each way instead of leave-one-stimulus-out: train on one group, test on the other. The two groups barely
share cortex (shapes at 0.6°, −0.75°; letters at 1.0–1.7°, −0.8/−0.9°), so this is the split with the least spatial
overlap.

- **shapes → letters:** train on the 12 shapes (1096 trials), test on the 6 letters of 201118c and d (122 trials;
  201118a is train-only).
- **letters → shapes:** train on the letters of 201118a, c, d (229 trials), test on the 12 shapes (1096 trials).
- The 1.9 ring is left out of both. Fit mask: hull 0.80 (3184 px). The activation mask, built from the shapes,
  covers only 28–75% of the letters' strong response.
- Code: script 35 `--test-group 'letter_*' --group-name letters` (or the 12 shape ids `--group-name shapes`), run tags
  `shapes-to-letters` / `letters-to-shapes`; scoring `score_groups.py` → `results/group_scores.csv`,
  `results/per_stimulus.csv`.
- Fair intercept as everywhere, so the "average map" is the training group's mean map.
- Each letter is scored as two conditions (letter @ session), because the sessions put it at different positions.
  With the letter pooled over sessions, C+1's pixel r came out above its ceiling (0.37 vs 0.23): the ceiling counted the
  position difference as noise.

## Results (balanced: 5 shape groups, or 6 letters)

| readout | shapes → letters, mean-map r | letters → shapes, mean-map r | leave one shape out, mean-map r |
|---|---|---|---|
| C+1 | **0.50** | **0.53** | 0.72 |
| gain | 0.00 | 0.35 | **0.74** |
| full linear map | −0.03 | 0.06 | 0.66 |
| pixel-wise | 0.08 | 0.11 | 0.45 |
| average map (training group) | −0.21 | 0.03 | 0.68 |
| noise ceiling | 0.91 | 0.94 | 0.94 |

Trial r, balanced: shapes → letters C+1 0.37 (ceiling 0.62), the rest −0.15 to 0.06; letters → shapes C+1 0.25,
gain 0.17 (ceiling 0.44).

### Per-pixel scores (not balanced: per pixel over all test trials or test conditions)

Pixel r (trials): per pixel, measured vs predicted across all test trials, averaged over pixels.

| readout | shapes → letters | letters → shapes | leave one shape out |
|---|---|---|---|
| C+1 | **0.37** | **0.13** | 0.06 |
| gain | 0.18 | 0.11 | 0.01 |
| full linear map | 0.12 | 0.12 | **0.11** |
| pixel-wise | 0.17 | 0.12 | 0.03 |
| average map (training group) | — | — | −0.26 |
| noise ceiling | 0.43 | 0.29 | 0.29 |

Pixel r (stimuli): per pixel, across the test conditions' mean maps (12 letter @ session, or 12 shapes).

| readout | shapes → letters | letters → shapes | leave one shape out |
|---|---|---|---|
| C+1 | **0.53** | 0.11 | −0.10 |
| gain | 0.29 | **0.22** | −0.17 |
| full linear map | 0.25 | 0.17 | **0.22** |
| pixel-wise | 0.27 | 0.18 | −0.12 |
| average map (training group) | — | — | −0.74 |
| noise ceiling | 0.74 | 0.89 | 0.89 |

"—": undefined. In a one-fold split the average map is one fixed map for every test trial, so a pixel's prediction
doesn't vary and its correlation can't be computed. (In leave-one-out it changes from fold to fold, which is why it
gets a strongly negative score there.)

- **Shapes → letters:** C+1 reaches 86% of the pixel-r ceiling across trials (0.37 of 0.43) and 72% across conditions
  (0.53 of 0.74). Much of that is position: the letters sit at two positions (sessions c and d), and the mapping
  predicts where each one lands.
- **Letters → shapes:** all readouts are close (0.11–0.13 across trials); gain is best across stimuli (0.22). The
  shapes all share one centre, so only the shape-specific differences are left to predict, and 229 letter trials
  give little to learn them from.
- **Leave one shape out:** the full linear map is the only readout above zero across stimuli (0.22), as before.

## Findings

- **Only C+1 generalises to the other group,** in both directions, at about half the ceiling. Every readout with
  per-pixel parameters collapses: their per-pixel parts were learned where the training group responded.
- **Gain, the best leave-one-out readout, fails on the letters** (0.00). Its per-pixel gains were set by the shapes'
  positions. In the other direction it keeps part of its score (0.35).
- **Leave-one-out hides this.** With all shapes centred at one point, the average map alone gets 0.68, and the per-pixel
  readouts look as good as C+1. Here the average map is useless (−0.21, 0.03), and C+1 beats it by 0.50–0.70. That is
  the clearest evidence so far that the retinotopic mapping plus shared channel weights carries real information.
- **Caveat:** the hull was built from all 19 stimuli, letters included. 201118c has only 3–5 trials per letter.
