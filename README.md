# LIF-CoT

**Layerwise Injection and Feedback for Continuous Reasoning**

[中文说明](README.zh-CN.md)

LIF-CoT combines layerwise implicit reasoning with continuous hidden-state
feedback. At each reasoning position, an Emulator predicts one state per
Transformer layer. The Student projects and receives these states at its layer
inputs, then feeds its final normalized hidden state into the next continuous
position of both backbones.

This is the core research implementation. The architecture was previously
called **CocoMind** in local experiment records; LIF-CoT is its public name.
This release establishes a runnable implementation, not a confirmed performance
advantage. Full-data comparisons are ongoing. Weights, datasets, and local
experiment artifacts are not part of this repository.

```mermaid
flowchart LR
    P["Question and previous continuous states"] --> E["Emulator: layerwise states"]
    E --> M["Student projection MLPs"]
    M --> S["Student: layer-input injection"]
    P --> S
    S --> C["Final normalized hidden state"]
    C -->|"Embedding at next continuous position"| P
    S -->|"After fixed K continuous positions"| A["Answer tokens"]
```

## Architecture

The current backbone is GPT-2 Small: 12 layers, width 768, 12 attention heads.

| Component | Role | Approximate parameters |
|---|---|---:|
| Teacher | Learns explicit CoT and supplies layer-state targets in Phase 1 | 124M |
| Student | GPT-2 plus a `d → 4d → d` projection MLP for each layer | 181M |
| Emulator | GPT-2, lexical mixture, layerwise MLPs, LSTM, and depth attention | 255M |

The deployed reasoning system uses Student and Emulator, about **436M**
parameters in total. The Teacher is not used in Phase 2 or inference.

The vocabulary mixture is a categorical distribution over vocabulary-sized
components, rather than sparse expert routing. Injection **replaces** the
selected position's hidden state before each Transformer block. Text embeddings
remain separate between the two backbones; continuous vectors are shared
directly without a new alignment map.

## Training

Phase 1 follows four sequential steps:

| Step | Objective | Updated parameters |
|---|---|---|
| Teacher | Explicit CoT and answer cross-entropy | Teacher |
| Mind-reading Student | Answer CE with projected Teacher states injected | Student and its MLPs |
| Emulator | Teacher-state squared error / 2 plus lexical-component CE | Emulator |
| Coupling | Answer CE without explicit CoT | Emulator by default; Student frozen |

Phase 2 loads the independently evaluated coupled checkpoint and applies a
Coconut-style curriculum. With `max_latent_stage=3` and `c_thought=2`:

| Stage | Continuous positions | Explicit CoT |
|---|---:|---|
| 0 | 0 | All steps retained |
| 1 | 2 | First step removed |
| 2 | 4 | First two steps removed |
| 3 | 6 | First three steps removed |
| Terminal | 6 | All explicit steps removed |

Question, boundary, and continuous positions are masked with label `-100`.
Only remaining CoT and answer tokens receive CE supervision. Phase 2 does not
add the Phase 1 state-distillation loss. AdamW is recreated at curriculum
transitions.

Default Phase 2 strategy **A** updates the Student, including its projection
MLPs, while freezing Emulator weights. The Emulator still participates in
autograd with respect to continuous inputs. Strategy B updates only Emulator;
C updates both. Dropout is disabled in the coupled reasoning system; evaluation
mode does not disable gradients.

`K` is fixed by the curriculum or inference argument. Start/end markers are
provided by the input builder; the model does not learn an adaptive stopping
decision. Even at `K=0`, the initial reasoning position receives Emulator
injection. `K` continuous positions involve `K+1` Emulator interventions.

See [implementation details](docs/implementation.md) and
[experiment protocol](docs/experiments.md).

## Install

Tested with **Python 3.12**, **PyTorch 2.7.1**, **Transformers 4.36.2**, and
**Tokenizers 0.15.2** on Linux / WSL2. Training requires a CUDA GPU; mechanism
tests also run on CPU.

```bash
git clone https://github.com/TheUserWW/LIF-CoT.git
cd LIF-CoT
python3.12 -m venv .venv
source .venv/bin/activate

# CUDA 12.8 wheels, including Blackwell support
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[dev]'
python scripts/prepare_backbone.py
```

For CPU tests, install PyTorch from its CPU wheel index instead. GPT-2 artifacts
are downloaded explicitly by `prepare_backbone.py`; training loads cached
artifacts with `local_files_only=True`.

## Run a minimal end-to-end demo

The demo generates synthetic arithmetic data to test execution. It is not a
benchmark or a measure of reasoning quality.

```bash
python scripts/prepare_demo.py
python -m lif_cot train --config configs/smoke.yaml --run-dir outputs/demo
python -m lif_cot status --config configs/smoke.yaml --run-dir outputs/demo
python -m lif_cot infer --config configs/smoke.yaml --run-dir outputs/demo \
  --question 'A box has 12 counters and receives 5 more. How many are there?' \
  --latent-steps 1
```

The equivalent console entry point is `lif-cot`. Resume a run with the same
configuration and data using `--resume`. Checkpoints include model, optimizer,
update position, and Python / NumPy / Torch / CUDA RNG states. Resume does not
promise bitwise equivalence across different hardware or software environments.

## GSM8K

Download original examples, extract official equation annotations, verify pinned hashes, and
prepare a small reproducible subset:

```bash
python scripts/fetch_gsm8k.py
python -m lif_cot prepare --config configs/gpt2_sample.yaml
python -m lif_cot train --config configs/gpt2_sample.yaml --run-dir outputs/gsm8k-sample
```

The default download uses original examples. The historical 128-example pilot
sampled an augmented upstream training pool: use `fetch_gsm8k.py --augmented`
before preparing a new dataset directory if reproducing that data source.
Different data sources must not be presented as the same experiment.

The full-data preset uses 6973 original training questions, 500 held-out
validation questions, and 1319 independent official test questions:

The 2026-11-27 validity audit found that upstream `train_no_aug.txt` contains
natural-language rationales. Version 2 extracts `<<equation>>` annotations from
official GSM8K for every split. Earlier full-data runs that treated words as
steps are invalid for the intended protocol and must be rerun in a fresh
directory. The core model and training algorithm are unchanged.

```bash
python scripts/prepare_gsm8k_research.py
python -m lif_cot train --config configs/gsm8k_research.yaml --run-dir outputs/gsm8k-full
```

This command runs a single LIF-CoT experiment. The original local study's
date-specific five-model controller, Excel authoring environment, and process
monitors are intentionally outside this core release. No published paper score
is claimed to be reproduced by these presets.

## Tests and ablations

The initial release passed 32 local tests, including CUDA checks, with one
optional full-benchmark test skipped. A complete synthetic GPT-2 training and
evaluation run, editable installation, wheel build, and full-data preparation
were also checked. See the [validation record](docs/validation.json).

```bash
python scripts/prepare_backbone.py --tokenizer-only
python -m pytest -q

# Optional upstream reference-equivalence checks
python scripts/fetch_references.py
python -m pytest -q

# Optional CUDA BF16 / six-latent gradient checks
HYBRID_CUDA_TESTS=1 python -m pytest -q tests/test_cuda_training.py
```

Tests requiring downloaded upstream references or complete benchmark datasets
are explicitly skipped when these inputs are absent. `HYBRID_CUDA_TESTS` keeps
its historical name for compatibility.

`configs/experiments/` provides direct-answer, explicit CoT, implicit CoT,
official Coconut, no-Phase-1, and A/B/C configurations. For example:

```bash
python -m lif_cot baseline --baseline coconut --config configs/experiments/coconut.yaml
python -m lif_cot baseline --baseline hybrid_no_phase1 --config configs/experiments/hybrid_no_phase1.yaml
```

To compare freezing strategies from the same Phase 1 checkpoint, use
`scripts/fork_phase2.py`. Equal optimizer update counts do not imply equal
parameters, training tokens, FLOPs, or measured latency.

## Code map

| File | Purpose |
|---|---|
| `lif_cot/models/hybrid.py` | Main horizontal feedback loop, gradient-preserving state sharing |
| `lif_cot/models/implicit.py` | Teacher, Student, Emulator, and distillation |
| `lif_cot/models/backbone.py` | Layer-input interventions and GPT-2 execution |
| `lif_cot/training/phase1.py` | Four-step distillation and coupling |
| `lif_cot/training/phase2.py` | Phase 1 initialization gate and continuous curriculum |
| `lif_cot/training/engine.py` | AdamW, accumulation, validation, early stopping, resume |
| `lif_cot/data.py` | Sequence construction and supervision masks |
| `lif_cot/evaluation.py` | Numeric answer evaluation and inference |

`from lif_cot import LIFCoT` exposes the main model class. Its internal legacy
name `HybridReasoner` and state-dict key structure are preserved for checkpoint
compatibility. Source provenance is recorded in `docs/source-provenance.json`.

## References and license

- Deng et al., [Implicit Chain of Thought Reasoning via Knowledge Distillation](https://arxiv.org/abs/2311.01460).
- Hao et al., [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769).

See `CITATION.cff` for this software's citation metadata. The project code is
MIT licensed. The vendored Coconut source retains its original MIT notice;
see [third-party notices](THIRD_PARTY_NOTICES.md).
