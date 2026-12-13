# Data guide

The main experiment uses two archives. Both are read directly by Python. The other files support sensitivity checks or supplementary results.

| File | Contents |
|---|---|
| `control.zip` | 480 menus, fixed-length configuration and 33,600 records across seven policies |
| `controlled_orders.zip` | 20,160 first-turn records across all six cyclic orders, with fixed padding |
| `retrydata.zip`, `orders.zip` | Original dynamic-padding evaluation and order study, including translated instructions in the latter |
| `trajectory.zip` | 192 four-leg journeys, chosen options, fixed-history responses and outcome flags |
| `ideas.zip` | 24 original Chinese prompts, 672 sampled responses, one per prompt, condition and model variant |
| `blind.csv`, `review.csv`, `review2.csv` | Deduplicated candidate texts and two sets of model ratings |
| `public.zip` | Prompt metadata, revisions, forced scores and 1,152 natural generation outcomes |
| `extended.zip` | 576 longer-budget generation outcomes with a different output instruction and item subset |

## Reading a record

In `control.zip`, `items.json` contains a list of menus with `id`, `domain`, `title`, `options` and `ok`. A candidate index runs from 0 (A) to 5 (F). Options in `ok` satisfy the initial constraints. For example, menu 50016 goes from Q to W. C, D and E are valid. If D becomes unavailable, the model must choose C or E.

The domain code `train` denotes held-out **route menus** in the training domain. `transfer` denotes two-tone print selection and `daily` denotes Chinese class selection. Model files use `base` for the original instruct model, `reward` for correctness training and `varied` for correctness plus diversity. The three training seeds are 101, 202 and 303.

In each policy file, `z` holds the six unnormalized letter scores and `mass` is their combined probability in the full vocabulary. `mode` is one of `first`, `history`, `neutral` or `cold`. The field `j` identifies the withdrawn option or is null on the first turn. The rotation index `k` is a left shift, so original option i moves to (i − k) modulo 6.

In the rating sheets, A means a different workable suggestion, B repeats the excluded idea, C violates a constraint or is unusable and U is unresolved. The generated examples are synthetic. The public checkpoint logs retain the selected letters, format indicators and token counts.

The column `delta` in the main results is the first method minus the second, expressed as a proportion. Multiply it by 100 for percentage points. For `vs_delete_self`, negative means that revision trails masking. See the [methods](../docs/methods.md) for the conditioning rules.
