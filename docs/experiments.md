# Experiment protocol

This repository supplies model and training code. It does not ship trained
weights or claim an established accuracy or efficiency improvement.

## Data

Each source text line has the ICoT format:

```text
question||<<equation_1>> <<equation_2>> #### answer
```

The shared prepared representation contains `question`, a list of `steps`, and
`answer`. A step is one whitespace-separated equation in the upstream v1 data.
Phase 1 preserves the original space/EOS format; Phase 2 uses newline-separated
remaining steps and explicit continuous-region markers.

`scripts/fetch_gsm8k.py` verifies each pinned file's SHA-256. By default it uses
the original training split. The pinned upstream `train_no_aug.txt` contains
natural-language rationales; it must never be whitespace-split as equations.
The script builds equation-only `train.txt` from official GSM8K annotations,
excluding the 500 dev questions. The optional `--augmented` flag selects
the much larger historical training pool instead. The two sources are not
interchangeable experimental conditions.

`scripts/prepare_gsm8k_research.py` cross-checks all original questions and
answers against pinned official GSM8K files. It uses 6973 training, 500
validation, and 1319 test examples, with no length-based example removal.
Every split uses the same official `<<equation>>` annotations. The 89 / 6 / 18
train / dev / test items without annotations are retained with zero rationale
steps. The corrected output is `gsm8k-original-full-v2`.

The November 27 validity audit found that the earlier v1 full-data preparation
used natural-language words as training steps while dev/test used equations.
That local full-data run was invalidated and stopped; its weights and logs
cannot substantiate the intended controlled comparison. The earlier 128-item
pilot used the augmented equation pool and is a separate exploratory condition.
It is not replicated by the default original-only sample download.

## Presets

- `smoke.yaml`: synthetic arithmetic, one optimizer update per Phase 1 step,
  short continuous curriculum. Execution test only.
- `gpt2_sample.yaml`: 128 train, 12 validation, 12 test; Phase 1 budgets
  40 / 30 / 40 / 20 updates and five Phase 2 stages of 12 updates each.
- `gsm8k_research.yaml`: original full-data preset; batch 1, accumulation 32,
  BF16; maximum Phase 1 epochs 15 / 15 / 30 / 20 and Phase 2 epochs
  3 / 3 / 3 / 3 / 13. Early stopping uses four unsuccessful validation checks.

The sample trainer monitors four validation examples by default. Set
`training.validation_examples: 0` to monitor the complete prepared validation
set, as the full-data preset does.

The portable full-data preset is one training run at its configured learning
rate. It does not execute the local study's separate learning-rate search or
all five comparison runs automatically. Record any selection trials separately.

## Interpreting comparisons

Use held-out answers for accuracy. Training loss diagnoses optimization, and
losses from different curriculum stages or objectives are not directly ranked.
Keep data hashes, decoding budget, seed, checkpoint policy, and evaluation
format explicit. Different models have different parameter and compute budgets;
report measured latency and memory alongside scores.

The main mechanism questions are whether Phase 1 distillation helps, whether
horizontal feedback adds value beyond the implicit system, and whether the
two mechanisms interact. Freezing A/B/C and no-Phase-1 configurations are
available, but their presence is not evidence that those experiments have run.

The built-in evaluator is intended for numeric-answer data in the supplied
format. General-purpose instruction following, BBH protocols, and symbolic
mathematics grading require appropriate independent evaluation setups.
