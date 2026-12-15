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

## Paired station study

The four archives named `paired_{size}.zip` and `reverse_{size}.zip` contain the same 540 pairs of menus. Training used alphabet A (P through Y) in `paired` and B (G through O plus Z) in `reverse`. The raw group names `familiar` and `renamed` always denote **test alphabets A and B**, even when training used B. Match on `id` across alphabets. The canonical `block` keeps the original ordered endpoints in A.

Each archive holds the runtime versions in `env.json`, the ordered list in `menus.json`, one `base.json` and three `reward{seed}.json` files. Each menu contributes four consecutive rows in each score file. The first scores the initial answer. The next three score a dialogue withdrawing each option in `ok`, in list order. Columns 1–6 are the A–F logits. Column 7 is the combined vocabulary probability of those six tokens. The base scores are shared across training alphabets within each model size.

- `paired_transfer.csv` shows before, after and after-minus-before for each cell. In rows labeled B-A, subtract test A from test B before differencing. Seed columns are individual changes.
- `crossover.csv` contrasts changes on matching and differing alphabets. Intervals resample endpoint blocks, keeping seeds and paired items together.
- `pilot_gap.csv` applies the same metrics to the original three tasks.
- `temperature.csv` reports levels per seed. Temperature applies to all draws except in columns beginning with `retry_only`, where the first draw always uses T=1. The uniform row is the infinite-temperature limit on six choices.
- `any_k` and `two_k` count at least one valid answer and at least two distinct valid answers in k independent draws. `gap` is revision minus masking. For metrics starting with `fixed_`, the original model determines which valid option is withdrawn.
