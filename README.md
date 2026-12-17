# Retry Bench

**When the first answer was right, what happens if it stops being an option?**

[中文研究摘要](README.zh-CN.md) · [Methods](docs/methods.md) · [Interactive report in Chinese](docs/report.zh-CN.html) · [Reproduce](docs/reproduction.md) · [Results](results/retry_contrasts.csv) · [MIT License](LICENSE)

A route from Q to W via S works. Then S closes. A useful second answer has to avoid S **and** still get from Q to W.

## New study · Eight attempts, two routes

We tested 540 new route menus in two alphabets, crossing training and test alphabets at two Qwen2.5-Instruct sizes with three training seeds. **First-answer accuracy rose in all eight cells, while the chance of finding two different valid routes in eight independent draws fell in every cell.** On the original alphabet, 0.5B improved from 59.70% to 90.99% on the first draw. Its two-route coverage fell from 85.74% to 41.37%. The latter probability is computed exactly from the six option scores. Uniform guessing gets 89.08% on this coverage measure and only 50% first-answer accuracy.

We also reversed the training alphabet. The larger shortfall of conversational revision against masking stayed with the same test alphabet. Intervals for the matched-versus-crossed difference include zero at both sizes under each policy’s own first-choice weights.

[Study in Chinese](docs/paired-transfer.zh-CN.md) · [Cell estimates](results/paired_transfer.csv) · [Crossover](results/crossover.csv) · [Decoding temperature](results/temperature.csv) · [Reproduction](docs/reproduction.md#paired-station-study)

## Original pilot

This pilot compares three ways to get another valid answer from the same starting point. On route selection, training for correctness made explicit revision more successful. A simpler procedure gained even more by deleting the unavailable choice from the original distribution and sampling again.

![Paired changes in the success of three retry policies on route, printing and class selection menus](docs/retry.svg)

## Which comparison changes the conclusion?

Each row conditions on a valid first answer. The first option to remove is drawn from the model's distribution over valid options. The score is the probability that the second answer is **different and valid**.

| Retry policy on 160 route menus | Before | After | Change in percentage points [95% interval] |
|---|---:|---:|---:|
| Redraw from the original distribution | 14.83% | 11.20% | −3.63 [−6.96, −0.25] |
| Revise after explicit withdrawal in chat | 51.28% | 62.54% | +11.26 [+8.23, +14.53] |
| Mask the withdrawn option and renormalize | 61.74% | 81.73% | +19.99 [+15.24, +24.36] |

The revision advantage over redraw grew by **14.89 points**. Its shortfall against masking grew by **8.73 points**. Masking uses only the identity of the withdrawn choice. It never sees the answer key.

The result depends on the task. On Chinese class selection, revision beat masking after training, 61.97% to 52.79%. On printing, the gap narrowed. The [paired estimates](results/retry_contrasts.csv) report all three families, including the diversity-reward arm and the controls for first-choice weighting.

## Two checks that matter

- **Repeated questions.** The 160 route menus comprise 77 origin–destination pairs. All 77 occur in training with other menus. Resampling whole pairs places the widening shortfall at 4.73 to 12.70 points, compared with 4.52 to 12.85 when resampling individual menus. [Grouped results](results/grouped.csv)
- **Presentation order.** Counting all attempts, the probability of two different valid routes fell from 13.34% to 11.86% when both draws shared a random cyclic order. It rose from 36.53% to 43.83% when the order was drawn independently each time. This intervention moves labels, slots and neighbors together. [Order experiment](docs/methods.md#presentation-order)

## Run locally

Clone the repository, then run the following in its root with Python 3.10 or newer. The analysis uses the standard library, the saved scores and no network access.

```sh
python3 -m unittest discover -s tests -v
python3 reproduce.py
```

Open `build/report.zh-CN.html` in a browser. Switch between task families, withdraw any of the three initially valid choices and inspect how the model allocates its probability. GitHub displays HTML as source, so download the [prebuilt file](docs/report.zh-CN.html) to use it offline.

## Scope

This is an exploratory study of **Qwen2.5-1.5B-Instruct** with LoRA updates. Training optimizes exact expected reward over six letters for 80 steps with three seeds per objective. Each of 480 evaluation menus has three valid choices. The training objective, constrained outputs and option order all matter for interpretation.

The [supplementary experiments](docs/methods.md#supplementary-experiments) cover 192 four-leg routes, 24 open-ended Chinese requests and 1,728 generations from three public checkpoints. These checks do not establish a general effect of reinforcement learning on creativity. In particular, generation limits and parsing failures affect the public models differently.

## Related work

[Yue et al.](https://arxiv.org/abs/2504.13837) and [ProRL](https://arxiv.org/abs/2505.24864) motivate the distinction between average performance and coverage. [ModeBench](https://arxiv.org/abs/2610.11064) defines the same pairwise correct-mode diversity used here. [NoveltyBench](https://arxiv.org/abs/2504.05228) studies repeated and in-context generation. [Zheng et al.](https://arxiv.org/abs/2309.03882) study multiple-choice order effects. Our question is how the estimated gain changes when the same withdrawn option is evaluated against both redraw and masking.

## License

The original code, documentation and benchmark materials are available under the [MIT License](LICENSE). Third-party models and dependencies retain their respective licenses.
