# Project rules

VSD encoding of macaque V1. These rules hold in every session.

## The agreed settings

`configs/comparison/agreed.yaml` is the only source of truth for the model comparison: data, alignment, mask, scored pixels, training trials, folds, penalty rule, models and tests, plus the list of decisions with dates and reasons.

- Read it before planning, running, scoring or reporting anything about the comparison.
- Run the comparison only with `scripts/48_run_agreed_comparison.py`, which builds every run from that file.
- Don't quote results from runs that fail `scripts/py scripts/48_run_agreed_comparison.py --check`.

## Before a large run

A large run is anything over about 10 minutes, or a rerun of several models.

1. Show the user **all the rules and settings** it will use: data, alignment, mask, scored pixels, features, held-out stimuli, training trials, penalty, models and tests (`--plan` prints them).
2. Say what changed since the last run, which models it affects, and which finished runs can be kept and why.
3. Give the expected time, and any issue we haven't discussed.
4. **Wait for the user's OK.** Only then use `--approved`.

## When a decision or rule changes

1. Check **every** model, and every part of the two-part models (combined, all-in), against the new rule. Not only the model where the problem showed up.
2. Update `agreed.yaml`: the setting, a line in `decisions`, a new `run_prefix`, and `valid_from_utc`. If the change isn't covered by the check in `src/evaluation/agreed_settings.py`, add it there.
3. Update the presenter (`Reports/ISFN_Poster/presenter/poster_presenter.md`, then `make_pdf.py`), and mark old results there as outdated.
4. Choose rules from the training data or for a stated reason, never because they give better test scores. If a problem was noticed on test scores, say so.

## Comparing models

- Never put models with different rules in one table or figure. The scoring and figure scripts refuse it. `--allow-old-rules` is only for looking at old runs; its outputs are marked NOT-AGREED and are not for reports or the poster.
- Show scores next to the noise ceiling and the average map.

## Words

- In prose, blood-vessel "registration" is called "blood-vessel alignment"; "registration" means the Schira mapping. Names in the code stay as they are.

## Practical

- Run Python with `scripts/py <script>`.
- Memory: one heavy model at a time (about 13 GB), plus one light lane.
- Don't commit, push or delete results unless the user asks.
