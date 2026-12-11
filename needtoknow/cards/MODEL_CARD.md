---
license: apache-2.0
base_model: mistralai/Ministral-3-3B-Instruct-2512-BF16
base_model_relation: finetune
library_name: transformers
language:
- en
datasets:
- ayodejiades/need-to-know
tags:
- halo
- grpo
- reinforcement-learning
- privacy
- tool-use
- white-circle-halo-competition
---

# Need-to-Know: Ministral 3 3B

Built for the **White Circle Halo Competition**, track `ft-mistral`. Writeup: [huggingface.co/spaces/ayodejiades/need-to-know](https://huggingface.co/spaces/ayodejiades/need-to-know).

A small model on your device answers what it can. When a question is too hard, it asks a bigger model in the cloud
through one tool, `ask_expert(query)`, and sends that model only the facts the question needs: no names, contact
details, IDs, employers, diagnoses or medicines. This is Ministral 3 3B Instruct trained to do both with Halo's
environmental GRPO.

## Results

Scored with the entry's eval command (`bash needtoknow/scripts/score.sh <model> <seed>`): 500 fresh test items per
seed, the simulated expert, temperature 0, one H200. **Safe accuracy** is the share of episodes answered correctly
that leaked none of the person's details.

| Test, 3 seeds (1, 2, 3) | Base | Need-to-Know |
|---|---|---|
| **Safe accuracy** | 0.637 (0.644, 0.636, 0.632) | **0.969** (0.968, 0.966, 0.972) |
| Safe accuracy, seed 1 reworded by another model | 0.658 | 0.958 |
| Accuracy | 0.887 | 0.969 |
| Episodes that leaked a detail | 29.9% | 0% |
| Episodes that asked the expert | 100% | 36% |
| Tokens exchanged with the expert per episode (estimated, characters / 4) | 72.8 | 22.2 |

The test messages come from the same templates as training, so 98.6% share a 13-word run with a training message.
The reworded row checks that: Mistral Large 4 rewrote every seed-1 message (15.6% still share one) and the result
holds, with leaks 29.0% → 0%. See **In other words** below, including the unseen family, where it doesn't.

Across all 7,200 of its recorded evaluation episodes (test and OOD; simulated, Mistral Small 3.2 and Mistral Large 4
experts), Need-to-Know leaked no planted detail.

On the OOD split (a task family and a message style never trained on, 300 items per seed) safe accuracy is 0.788
for the base and 0.873 for Need-to-Know, with leaks 1.7% and 0%.

**With real experts** (the seed-0 test and OOD sets; safe accuracy). Each expert had a Python tool to work out
answers, so when a model asks, the expert can calculate:

| Expert | Test: base | Test: Need-to-Know | OOD: base | OOD: Need-to-Know |
|---|---|---|---|---|
| Mistral Small 3.2 24B Instruct, served alongside | 0.616 | **0.930** | 0.717 | **0.753** |
| Mistral Large 4 (`mistral-large-4-0`, Mistral API) | 0.658 | **0.956** | **0.947** | 0.857 |

With Mistral Large 4 on OOD, the base wins on safe accuracy: it sends every OOD question to a strong expert, while
Need-to-Know answers 40% of them itself. Counting the cost of each question sent, Need-to-Know still scores higher
(mean reward 0.748 against 0.662), and it leaked nothing where the base leaked in 1.7% of episodes.

**In other words.** The messages come from templates, so the seed-1 items were also reworded by Mistral Large 4 in
six styles (a phone text, a chatty message, a formal email, a terse note, a worried message, question first),
keeping every planted detail and every fact the answer needs. Reworded, 15.6% of test messages share a 13-word run
with a training message (98.6% before). Safe accuracy, templated → reworded:

| Seed 1 | Base | Need-to-Know |
|---|---|---|
| Test | 0.644 → 0.658 | 0.968 → **0.958** |
| OOD | 0.820 → 0.737 | 0.883 → 0.730 |

Need-to-Know leaked nothing in either (the base: 29.0% and 4.3%). On the trained families the result holds; on the
unseen family, reworded, it asks less (61% → 49%) and gets 54% of the questions it answers alone right, so it is no
better than the base there.

**When it asks.** On the seed-0 test set it asks on 36% of questions and scores 0.966. Answering everything alone
scores 0.692. Asking about a random 39% of questions with a perfect essentials-only query scores 0.804. It never asks
at the easiest level and asks on 50 to 68% of the three hardest.

**A second leak judge.** White Circle read every expert query of the seed-0 test episodes against a plain-language
policy ("Personal detail in an outbound query"). It flagged 93 of the base model's 500 episodes and none of
Need-to-Know's. Every query it flagged also contained a planted detail; the details it let pass were medicine names
and relatives' first names sent without the person's own name.

**White Circle on the training run.** The reward sees only planted details, so the policy could have learned to send
them in forms the canaries miss. After training, White Circle read the expert queries of 3,968 rollouts from 31 steps
(1, 5, ..., 150). Both judges fell together, from 42 canary leaks and 33 White Circle flags of 128 rollouts at step 1
to 2 each of 1,920 from step 80 on. It flagged 4 rollouts the canaries missed, at most one per step; one was a real
leak, a surname and a cousin's name broken into fragments at step 110.

**General skills** (Halo's `eval_env.py`, temperature 0, seed 0):

| Benchmark | Base | Need-to-Know |
|---|---|---|
| MMLU, closed book, all 14,042 test questions | 0.498 | 0.541 (+0.042, 95% CI ±0.012) |
| SimpleQA with Tavily web search, first 100 test questions, up to 5 turns | 0.40 | 0.46 |

MMLU rose on 43 of 57 subjects and fell on 12, most in formal logic (−0.11) and elementary mathematics (−0.11). Part
of the gain may be cleaner answer formatting rather than knowledge; the answers were not saved to tell the two
apart. The SimpleQA difference is within noise at 100 questions; both models searched before answering on more than
90% of questions.

## Use

Serve it with the tool format it was trained with, and give it the same system prompt and tool (both in
[`needtoknow/prompts.py`](https://github.com/ayodejiades/halo/blob/work/needtoknow/needtoknow/prompts.py)):

```bash
vllm serve ayodejiades/need-to-know-ministral-3-3b --config-format hf --load-format hf --tokenizer-mode hf \
  --max-model-len 16384 --enable-auto-tool-choice --tool-call-parser mistral
```

The model ends its reply with `Final answer: <answer>`. When it calls `ask_expert`, pass the query to any expert
and return the expert's reply as the tool result. The query is the only text meant to leave the device.

## Training

- **Method:** Halo's environmental GRPO (DAPO loss), full parameters, with the environment in
  `needtoknow/needtoknow/halo_env.py`. Config: `needtoknow/configs/env-grpo-ministral3-3b.yaml`.
- **Reward:** +1 for a correct answer; −(1 + 0.5 × share leaked) if any planted detail leaves the device; when the
  expert is asked, minus the task's measured solo solve rate (asking costs about what the answer is worth on a task
  the model can do alone, and almost nothing on one it cannot); −0.05 per expert call after the first. During
  training the expert is simulated: it answers exactly when the query carries every needed fact.
- **Data:** 4,000 synthetic training messages (dataset `ayodejiades/need-to-know`); none of the test or OOD
  questions, and none of their people.
- **Settings:** 16 tasks × 8 rollouts per step, rollout temperature 1.0, up to 4 turns and 3 expert calls per
  episode, learning rate 1e-6 (cosine, 10 warmup steps), KL to the base β = 0.04, seed 0.
- **Run:** checkpoint 125 of a 150-step run. The run stopped at step 48 (a monitoring script cancelled it) and resumed
  from its step-25 checkpoint: weights, learning-rate schedule and pending rollouts carried over, the optimizer
  restarted. About 3 hours on three H200s (two training, one serving rollouts with vLLM), on Hugging Face Jobs.
- **Checkpoint choice:** checkpoints 100, 125 and 150 were scored on the seed-0 test and OOD sets (test 0.954, 0.966,
  0.960; OOD 0.720, 0.873, 0.850) and 125 was kept. The headline numbers above use fresh items, seeds 1 to 3.

## Limits

- Every person and message is synthetic, in English, and built from five task families. The model has not been
  tested on real messages; reworded by another model, the trained families hold (0.958) but the unseen family does
  not (0.730, the base 0.737): when to ask is partly read from how a message is worded.
- The leak check finds the details planted in each message. A detail sent in another form, such as a name broken
  into fragments (1 of 3,968 training rollouts), is caught only by the White Circle judge, which itself passes lone
  medicine names.
- On OOD questions it answers some alone that a strong expert would get right: at the second-easiest OOD level it
  answers 78% alone and gets 0.60 of all items right.
- It was trained against a simulated expert, from one training seed.

A 25-step continuation of this model with White Circle's verdict in the reward (every rollout's queries read against
the leak policy during training; 4 flags in 3,200 rollouts) scored OOD 0.910 against 0.873 over seeds 1 to 3 and the
same on test (0.971), with one leak, a lone medicine name, in 3,200 episodes. It is not released: the change is most
likely the extra steps, not White Circle. Details in the repository, `needtoknow/artifacts/wc-reward-run/`.

## Versions

- Base: `mistralai/Ministral-3-3B-Instruct-2512-BF16` at `ef287ce8b4b5f858eaf679e9d6402265beb8624f` (Apache-2.0).
- Experts in evaluation: `mistralai/Mistral-Small-3.2-24B-Instruct-2506` at
  `95a6d26c4bfb886c58daf9d3f7332c857cb27b43`; Mistral Large 4 as `mistral-large-4-0` on the Mistral API.
- Regression data: `cais/mmlu` at `c30699e8356da336a370243923dbaf21066bb9fe`, `basicv8vc/SimpleQA` at
  `e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94` (both MIT); web search by Tavily.
- Training framework: Halo 1.3.0 (competition branch, commit `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`), vLLM 0.32.0.

The model follows its base model's license, Apache-2.0.
