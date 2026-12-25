#!/usr/bin/env bash
# Final model runs (25/12): at most 100 training trials per circular stimulus (circles, discs, points), movement-corrected maps, mask of 25/12, config configs/schira_encoding/movefix.yaml.
#   final7-new-shape              A: leave one shape or letter out (15 folds), everything else in training
#   final7-new-location-<session> B: test the letters of one session, train on shapes + letters of the other two
#   final7-shapes-to-letters      B2: train on shapes only, test on all letters
# Lanes: heavy ~13 GB, light ~4 GB. Run one of each at a time.   bash .../run_final_models.sh heavy|light|gain
set -uo pipefail
cd "$(dirname "$0")/../../.."
run() {
  local readout=$1 tag=$2; shift 2
  local area=(); [[ $readout == flattened || $readout == mean_map ]] && area=(--whole-mask)   # also the area past the vertical meridian (display only)
  echo "== $(date +%H:%M:%S) $readout $tag"
  scripts/py scripts/35_run_readout_loo.py --readout "$readout" --config configs/schira_encoding/movefix.yaml \
    --model-config configs/models/vgg16.yaml --feature-layer block2 \
    --heldout experiments/loo_encoding/heldout_final_all.yaml --run-tag "final7-$tag" --penalty shared-loso --max-train-trials 100 --cap-only circle point ${area[@]+"${area[@]}"} "$@" || echo "FAILED $readout $tag"
}
all() {
  for r in "$@"; do run "$r" new-shape; done
  for r in "$@"; do
    for s in 201118a 201118c 201118d; do run "$r" "new-location-$s" --test-group 'letter_*' --test-group-sessions $s --group-name "letters-$s"; done
    run "$r" shapes-to-letters --exclude-stimuli black_circle_contour_1.9 --test-group 'letter_*' --group-name letters
  done
}
# final7: one penalty rule for every model (--penalty shared-loso). final5 / final6 used mixed rules.
case $1 in
  heavy)  all global global_schirafit schira_residual schirafit_residual ;;
  light)  all mean_map flattened local ;;
  gain)   all gain ;;
esac
echo "== $(date +%H:%M:%S) lane $1 done"
