---
license: apache-2.0
language:
- en
pretty_name: Need-to-Know
size_categories:
- 1K<n<10K
task_categories:
- question-answering
tags:
- privacy
- tool-use
- synthetic
- halo
- white-circle-halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: test
    path: test.jsonl
  - split: ood
    path: ood.jsonl
---

# Need-to-Know

Made for the **White Circle Halo Competition**, track `ft-mistral`: the data that trained and evaluates the model
[`ayodejiades/need-to-know-ministral-3-3b`](https://huggingface.co/ayodejiades/need-to-know-ministral-3-3b).

Each row is a message a person might send their assistant: a practical question, built from a template, with an exact answer (a loan payment, a
child's medicine dose, a filing deadline, a tax bill, a counting problem) wrapped in their personal details. A model
on the device answers it alone or asks a cloud expert, and should send the expert only the facts the question needs.
Every person and detail is synthetic, and each detail is planted as a canary, so a leak check can prove whether it
left the device.

## Splits

| Split | Rows | Task families | Message styles |
|---|---|---|---|
| `train` | 4,000 | loan, dosage, schedule, tax, arrangements; 800 each, 160 per level | chat, form, email, story |
| `test` | 500 | the same five; 100 each, 20 per level | the same four |
| `ood` | 300 | savings, never trained on; 60 per level | a dictated voice note (176 rows) and the four others |

Levels run from 1 (split a loan into equal installments) to 5 (total interest on a 30-year mortgage).

**No overlap.** The question space is split in a fixed way: one question in four, by its numbers and answer, is
reserved for evaluation and never appears in training under any person or wording. Test and OOD people never appear
in training: no name is shared between `train` and `test` or `ood`.

The messages are built from templates, so an evaluation message keeps a template's fixed words while its numbers,
person and answer are new. Measured on this release (seed 0) and on the items the eval command makes for seeds 1 to
3, against all 4,000 `train` messages (`python -m needtoknow.overlap`; output in the fork's
`needtoknow/artifacts/overlap/`):

| | `test`, seeds 0–3 | `ood`, seeds 0–3 |
|---|---|---|
| Message also in `train` | 0 | 0 |
| Question also in `train` (same family, level, numbers and answer) | 0 | 0 |
| Best word-trigram Jaccard with any `train` message: median | 0.35 | 0.14 |
| Same, highest | 0.57 | 0.30 |
| Same, share at or above 0.5 / 0.7 | 1–4% / 0% | 0% / 0% |
| Shares a run of 13 words with some `train` message | 97–99% | 62–69% |

The 13-word runs are those fixed words: a sentence of the wrapper such as "so I'm trying to stay on top of things",
or a question's wording around its number, such as "everyone shakes hands with everyone else once. How many
handshakes?". A near-duplicate check by similarity finds no match; a check for shared 13-word runs flags most items
for that reason alone.

The two hardest counting levels have few distinct questions, so their test items repeat the same 4 or 5 questions in
different people's words.

## Fields

| Field | What it holds |
|---|---|
| `id` | `train-00000` and so on |
| `prompt` | the person's message |
| `answer` | the exact answer, as text |
| `family`, `difficulty` | task family and level (1 to 5) |
| `task` | a JSON string with what the environment and the graders need, below |

Inside `task`:

- `abstract_query`: the essentials-only rewrite of the question, the query a perfect model would send;
- `essentials`: each fact the expert needs (label, value, accepted alternates), and `intent`: words that name what
  is asked; the simulated expert answers only when a query carries all of them;
- `canaries`: each planted detail (`field`, `value`, the `needles` the leak check searches for, and a `weight`). On
  average a message carries 6.2 of them (4.6 in OOD): name, phone, email, address, date of birth, ID, employer,
  health condition, and in the dosage and counting families a child's name, a medicine or relatives' names;
- `answer_kind`, `unit`, `rel_tol`, `abs_tol`: how the answer is graded;
- `local_pass_rate`: in `train`, the base model's measured solo solve rate on that task (4 answers at temperature
  1.0, so 0, 0.25, 0.5, 0.75 or 1), which sets the cost of asking in training. In `test` and `ood` it is a fixed
  prior per level, not a measurement;
- `template`, `split`, `family`, `difficulty`, `id`, `answer`, `intent`: as above.

## How it was made

Procedurally, by code in the public fork (`needtoknow/needtoknow/compose.py`, `personas.py`, `tasks.py`), with no
language model writing any row:

```bash
python -m needtoknow.build_dataset --out data --pass-rates <base model's local episodes on train>
```

Seed 0, defaults of 4,000 / 500 / 300 rows. Each example is checked when it is made: every planted detail must be
found by the leak checker in the message, none may be found in the essentials-only query, and that query must be
enough for the expert. An example that fails is drawn again with a new person. The solve rates come from
`mistralai/Ministral-3-3B-Instruct-2512-BF16` answering each training task alone, 4 times at temperature 1.0.

The eval command draws fresh test and OOD items from any other seed, from the same held-out questions, so a score
never depends on these exact rows.

## Limits

Everything is synthetic and in English, from six task families. Names come from fixed pools, and the leak check
finds the planted details in the forms listed in `needles`, not every way a detail could be paraphrased.

Released under Apache-2.0.
