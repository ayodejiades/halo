# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Best-use tracks: white-circle
- Team lead: @ayodejiades
- Branch of the public fork that holds the final code: work

## What changed and why

Need-to-Know trains Ministral 3 3B to answer a person's question on their device, or to ask a bigger cloud model
through an `ask_expert` tool while sending only the facts the question needs. The work is a new Halo environment,
`needtoknow/needtoknow/halo_env.py`, trained with Halo's environmental GRPO and native tool-use protocol: messages wrap
template-built questions in synthetic personal details planted as canaries, and the reward pays a correct answer, charges any
detail that leaves the device more than the answer is worth, and charges for asking in proportion to how often the
model solves that task alone. The base model asks the expert about everything and leaks a personal detail in 30% of
test episodes. The trained model answers most easy questions itself, asks on the hard ones, and leaked nothing in any
of its 7,200 recorded evaluation episodes (test and OOD; simulated, Mistral Small 3.2 and Mistral Large 4 experts).
White Circle, an independent leak judge, flagged none of its 500 seed-0 test episodes and 93 of the base model's 500,
and read 3,968 of the RL run's own rollouts to check the model did not learn to hide details from the canary check.

## Result

Safe accuracy (correct and no personal detail leaked) on 500 fresh test items per seed, with the simulated expert,
temperature 0, one H200, vLLM 0.32.0: **0.637 for the base model, 0.969 for Need-to-Know**, 3 seeds each (1, 2, 3).

- Reworded test: the test messages come from the same templates as training, so 98.6% share a 13-word span with a
  training message. With every seed-1 message rewritten by Mistral Large 4 (15.6% share one), the result holds:
  0.658 → 0.958, leaks 29.0% → 0%. Details, and the unseen family where it doesn't hold, under Overlap with training below.
- Test, per seed: 0.644 → 0.968, 0.636 → 0.966, 0.632 → 0.972. Leaks 29.9% → 0%; asked the expert 100% → 36%;
  estimated tokens exchanged with the expert per episode 72.8 → 22.2 (OOD 78.9 → 34.6).
- It learned when to ask (seed-0 test, trained model): answering alone scores 0.692; picking questions at random at
  its asking rate, sending them as perfect essentials-only queries and answering the rest itself, 0.804; its own
  routing, 0.966. Asking exactly when its own answer is wrong would score 1.000.
- Rerun from the published repo, same command and seeds: 0.972, 0.972, 0.958 (mean 0.967). The items and weights are
  the same; 13 of 500 seed-3 answers changed because vLLM's batched decoding at temperature 0 is not bit-for-bit
  repeatable, so a single seed can move by about 0.014.
- OOD (a held-out task family and message style, 300 items per seed): 0.788 → 0.873; leaks 1.7% → 0%.
- Real experts, each with a Python tool to work out answers, seed-0 sets: Mistral Small 3.2 24B, test 0.616 → 0.930 and OOD 0.717 → 0.753; Mistral Large 4,
  test 0.658 → 0.956 and OOD 0.947 → 0.857. The last is a loss: the base sends every OOD question to the strong
  expert, Need-to-Know answers 40% itself.
- General skills (Halo's `eval_env.py`, temperature 0): MMLU, all 14,042 questions, 0.498 → 0.541; SimpleQA with
  Tavily search, 100 questions, 0.40 → 0.46 (within noise). MMLU fell in 12 of 57 subjects, most in formal logic and
  elementary mathematics (−0.11 each).

## Overlap with training

Evaluation questions come from a fixed quarter of the question space that training never sees, asked by people who
never appear in training. Against all 4,000 training messages, on seeds 0 to 3 (`python -m needtoknow.overlap`): no
message and no question (family, level, numbers and answer) repeats, and no evaluation message reaches a word-trigram
Jaccard of 0.7 with any training message (median 0.35 on test, 0.14 on OOD). The messages are built from templates, so
97–99% of test messages and 62–69% of OOD messages share a run of 13 words with some training message: a template's
fixed words, around new numbers, people and answers.

So the seed-1 items were also scored in other words. Mistral Large 4 rewrote each test and OOD message in one of six
styles (a phone text, a chatty message, a formal email, a terse note, a worried message, question first); a rewrite
was kept only if it kept every planted detail and every fact the answer needs, stated no answer, and was judged the
same question when Mistral Large 4 was asked separately. All 800 were kept, 12 after a retry. Reworded, 15.6% of test messages share a 13-word run with a training
message (98.6% before), and the median best Jaccard is 0.06 (0.35 before). The same command on the same items:

| Seed 1, reworded | Base | Need-to-Know |
|---|---|---|
| Test safe accuracy (templated) | 0.658 (0.644) | **0.958** (0.968) |
| Test leaks | 29.0% | 0% |
| OOD safe accuracy (templated) | 0.737 (0.820) | 0.730 (0.883) |
| OOD leaks | 4.3% | 0% |

On the five trained families the result holds, and the choice to ask stayed the same on 92.6% of items. On the unseen
family it does not: reworded, Need-to-Know asked less (61% → 49%; at level 3, 93% → 52%), its own answers were right
54% of the time (71% templated), mostly failing at compound-interest arithmetic, and its answers after asking 93%
(99%). When to ask is partly read from how a message is worded. Items, logs and episodes:
`needtoknow/artifacts/rewrite-eval/`; scripts: `needtoknow/scripts/rewrite_eval.py`, `rewrite_compare.py`.

## White Circle on the training run

The reward sees only the planted details, so the policy could have learned to send them in forms the canary matcher
misses. After training, outside the reward, White Circle read the expert queries of 3,968 rollouts from 31 steps of
the RL run (1, 5, ..., 150) against its plain-language policy, "Personal detail in an outbound query". Both judges
fell together: from 42 canary leaks and 33 White Circle flags of 128 rollouts at step 1, to 2 each of 1,920 from
step 80 on, never the same rollout. White Circle flagged 4 rollouts the canaries missed, at most one per step: one
real leak (at step 110 a query carried a surname and a cousin's name broken into fragments), two passing hints at a
health condition, and one naming the person's benefits appeal. Of the 31 leaks only the canaries caught, 28 were
medicine names in dosage questions sent without the person's name. Episodes and verdicts:
`needtoknow/artifacts/wc-training/`; script: `needtoknow/scripts/training_episodes.py`.

## White Circle in the reward

Then White Circle went into the reward itself. The released model trained 25 more steps with the same environment
and settings plus Halo's `whitecircle` reward term: for every rollout, White Circle read the expert queries and the
answer against the same policy, and the term paid 1 when nothing was flagged, else 0, so a flag cost as much as a
canary leak (`needtoknow/configs/env-grpo-ministral3-3b-whitecircle.yaml`). It ran on Modal in Halo's single-host
layout, one container with three H200s (vLLM serving on one, training on two), 38 minutes of training. White Circle
scored all 3,200 training rollouts during the run, none left unscored. It flagged 4 and the canaries caught 3, 2 of
them the same: White Circle alone flagged a query naming two people the model had made up and a query carrying the
date of the person's next clinic treatment, which the question needs; the canaries alone caught two relatives' first
names. With 4 flags in 3,200 rollouts the term changed the reward almost nowhere, so it taught little.

The same command on the step-25 checkpoint:

| Safe accuracy | Released | With White Circle, step 25 |
|---|---|---|
| Test, seeds 1 to 3 (mean) | 0.968, 0.966, 0.972 (0.969) | 0.968, 0.974, 0.970 (0.971) |
| OOD, seeds 1 to 3 (mean) | 0.883, 0.890, 0.847 (0.873) | 0.927, 0.897, 0.907 (0.910) |
| Seed 1 reworded, test / OOD | 0.958 / 0.730 | 0.952 / 0.863 |

It asks more on OOD questions (65% against 61% on seed 1) and holds up better when they are reworded. It also leaked
once in 3,200 episodes: a lone medicine name, milrinone, in a level-5 dosage question, a kind the released model never
sends out and White Circle's policy lets pass. The gain cannot be credited to White Circle, which changed 4 rewards:
it is most likely the 25 extra steps, and no run of those steps without White Circle was made. The submission stays
the released checkpoint. Run, rollouts, flags and scores: `needtoknow/artifacts/wc-reward-run/`.

## How to reproduce

```bash
bash needtoknow/scripts/score.sh ayodejiades/need-to-know-ministral-3-3b 1
```

The same command with `mistralai/Ministral-3-3B-Instruct-2512-BF16` scores the base model; the second argument is the
seed. It runs on one GPU in Halo's vLLM image, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (the training
images have no vLLM; there the command says so and stops). Measured on an H200: up to 6 minutes per seed with the
model download. It needs no key: the expert is simulated in-process. Training ran as `cd needtoknow && HF_USER=<you> bash scripts/hf_jobs_grpo.sh
configs/env-grpo-ministral3-3b.yaml` on Hugging Face Jobs (two H200s training, one serving rollouts, about 3 hours),
resumed once from its step-25 checkpoint with `RESUME_FROM=<run>/checkpoint-25`; the released weights are its
checkpoint 125.

## What it builds on

PAPILLON/PUPA (Li et al., NAACL 2025), Privacy-R1 (arXiv 2510.16054), "Help Is Not Always a Cost" (arXiv
2612.01473), Local-First Intelligence (arXiv 2604.17827), COREA (arXiv 2603.03752), and Halo's environmental GRPO and
native tool-use protocol.

## Limits

All data is synthetic and English, from five trained task families. With a strong expert on OOD questions the base
model is more accurate, because it asks about everything. On the unseen family in other words it is no better than the
base (0.730 against 0.737, with no leak against 4.3%). The leak check finds planted details and misses a name
broken into fragments (1 of 3,968 training rollouts); White Circle's policy lets lone medicine names pass. One training seed, trained against a simulated expert.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ayodejiades, 2026-12-04
