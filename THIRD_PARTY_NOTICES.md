# Third-party notices

## Coconut

`lif_cot/_vendor/coconut.py` is the unmodified official Coconut implementation
from [facebookresearch/coconut](https://github.com/facebookresearch/coconut).
Copyright belongs to Meta Platforms, Inc. and affiliates. Its MIT license is
preserved in `lif_cot/_vendor/LICENSE_COCONUT`. The wrapper in
`lif_cot/models/official_coconut.py` supplies the common training interface and
cached answer decoding; it does not replace the original training forward.

Paper: [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769).

## Implicit CoT 2023 v1

The Teacher / Student / Emulator design and layer-input substitution follow
[Implicit Chain of Thought Reasoning via Knowledge Distillation](https://arxiv.org/abs/2311.01460)
and its [official implementation](https://github.com/da03/implicit_chain_of_thought).
This repository contains the research platform's implementation of the method,
including vocabulary-component supervision and explicit-position execution.

The upstream reference checkout is pinned in `references/upstream.json`.
`scripts/fetch_references.py` optionally downloads two upstream files for
equivalence tests. Those files are kept under ignored `third_party/` and are
not redistributed in this repository. The upstream source and any downloaded
datasets retain their own terms; this repository's MIT license does not
relicense them.

## Models and datasets

GPT-2 is loaded through Hugging Face Transformers. GSM8K data and the optional
ICoT representations are downloaded separately. No pretrained weights, dataset
contents, authentication material, or local experiment outputs are included.
