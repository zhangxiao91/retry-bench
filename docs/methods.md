# Experiment and estimands

## Menus and policies

For each item there are six choices and a set S of three valid choices. Each option represents a different plan. The first-turn distribution p is a softmax restricted to the six one-token letters A–F at temperature 1. Define V as the total probability on S and wᵢ = pᵢ / V for eligible i. All averages below are computed per menu first, then averaged equally over menus.

The policy selects a valid option i. This is an explicit conditioning step. We enumerate each eligible i instead of sampling which answer gets withdrawn. For each i we measure the probability of a valid alternative under the following policies.

| Policy | Probability of another valid answer after i | Input |
|---|---|---|
| Redraw | V − pᵢ | The original question |
| Revise | Sum of qᵢ(j) for j in S except i | The original question, assistant reply i and a user message ruling out i |
| Mask | (V − pᵢ) / (1 − pᵢ) | The original scores with choice i excluded |

Here qᵢ is the second-turn distribution. The main comparison averages each row with weights wᵢ. Redraw receives no feedback. Mask and revise both know the withdrawn identity, but a hard exclusion and an instruction are different interventions. The contrast combines how the model follows constraints and how it redistributes probability. It does not isolate a latent cognitive capability.

The probability of a different answer given that **both** attempts are valid is D = 1 − Σwᵢ² under independent sampling. This is [ModeBench PCMD](https://arxiv.org/html/2610.11064#S2.E2). The corresponding chance conditional on a valid **first** attempt is VD. The unconditional chance that two draws produce two different valid options is V²D. The report uses all three denominators and labels them separately.

## Controls

- The suffix `_self` weights withdrawals by the current policy. `_fixed` uses the initial checkpoint’s valid-choice probabilities. `_equal` gives each eligible withdrawal one third. Fixing weights at their pre-training values still widens the revision shortfall against masking by 10.87 points on routes.
- `neutral` replaces the previous answer with a brief acknowledgement and retains the withdrawal. `cold` includes the new restriction in the initial question. The equal-weight change in the history-minus-neutral contrast was +0.36 points [−0.51, +1.27] on routes. We cannot credit the improvement to remembering the preceding answer.
- `delete_self` removes an option **before** the second sample from the original distribution. The separate `history_mask` column in the summary removes that same choice **after** the new instruction has changed the scores.
- In the initial dynamic-padding run, changing batch composition moved an individual choice probability by as much as 0.502. The main analysis uses a fixed input length of 176 tokens and explicit nonpadding positions. Every unshifted menu was evaluated twice under this setup. The largest repeat discrepancy was zero across all seven model variants. Padding and position handling changed together.

## Training

A single NVIDIA L4 ran the controlled experiment. Qwen2.5-1.5B-Instruct received rank-8 LoRA adapters on the query and value projections, scale parameter 16, with no dropout. Each of 80 updates used 24 samples drawn without replacement within the step from 2,048 route menus. AdamW used a learning rate of 1.5 × 10⁻⁵, zero weight decay and gradient clipping at 1.0. Seed pairs were 101, 202 and 303.

The two objectives maximize V or V + 0.1D. Since six actions can be enumerated, the gradients use the exact expectation. The reward contains no withdrawal examples. This is a one-step finite-action study. It does not reproduce a full reasoning-model RL training pipeline.

The evaluation uses 160 held-out menus per family after excluding 16 pilot menus per family. The route, printing and Chinese class-selection tasks contain 77, 78 and 41 distinct stems. All route origin–destination pairs occur during training. The transfer tasks differ in language, subject matter and numeric constraints.

## Uncertainty

Within a menu we average paired seed results, compute each contrast, and resample menus with replacement 2,000 times. The reference intervals take sorted endpoints 49 and 1949 with zero-based indexing. The supplementary grouped analysis resamples whole question stems with replacement and retains every menu belonging to each drawn stem. Each replicate is weighted by its resulting menu count. Both procedures use seed 1201 for the primary contrasts.

These exploratory intervals summarize item sampling under the observed seeds. They exclude uncertainty over future training runs, architectures and task design. Several controls were added in response to the initial findings. Comparisons have no multiplicity adjustment.

## Presentation order

Each menu is rotated six ways and aligned back to its original plan identities before comparing answers. Write pᵢᵣ for the original probability on valid plan i in rotation r and Vᵣ for total valid mass. Expectations below are over equiprobable rotations.

- One shared rotation for both draws gives E[Vᵣ² − Σpᵢᵣ²].
- Independent rotations give E[Vᵣ]² − ΣE[pᵢᵣ]².
- Their difference is Σ Var(pᵢᵣ) − Var(Vᵣ). Its sign is unconstrained.

These quantities count invalid draws as failures. To condition on both answers being correct, divide by E[Vᵣ²] or E[Vᵣ]², respectively. A separate analysis normalizes within each rotation before averaging the six valid-choice distributions equally. This changes the weights. On class selection, the conditional increase under independent rotations is 0.42 points [−0.23, +1.02] with validity weighting, versus 0.87 points under equal weighting. Six rotations cover all slots for each option, but only six of 720 permutations.

## Supplementary experiments

**Four-leg routes.** The model greedily selects one route per leg of 192 journeys, retaining the previous conversation. Accuracy on all four legs rose from 87.5% to 91.0%. The probability of completing all four legs and then replacing the last choice rose from 45.3% to 53.3%. With identical valid histories supplied to both policies, last-leg replacement alone changed by +2.26 points [−1.04, +5.56]. A failed earlier step cannot be repaired for the joint score. Later diagnostic steps use a valid substitute. This protocol retained dynamic padding. Endpoints are given at every step.

**Open-ended Chinese tasks.** There are 24 prompts, four dialogue conditions and seven policies, with shared sampling seeds. The 168 history-conditioned answers yielded 46 unique task–answer pairs. Two model reviews agreed on 43 binary acceptance decisions and 32 four-way labels. The first reviewer saw some debugging examples. The second saw shuffled, deduplicated candidates. Neither is a human rating. One sample per policy and prompt offers limited evidence about creative range.

**Public checkpoints.** R1-Distill-Qwen-1.5B, DeepScaleR and NVIDIA Nemotron Research Reasoning Qwen 1.5B share an ancestor and differ in training. At 1,024 tokens, 77, 106 and 251 of 384 generations per model respectively hit the limit. An additional 192 generations per model used 3,072 tokens, different items and an explicit boxed-answer instruction. Only three of 64 first-turn prompts in this round yielded scorable answers from all three. The reported counts keep truncation, parse failure, repetition and invalid choices separate. Forced outputs after an empty thinking prefix have very low letter probability and should not be read as natural behavior.
