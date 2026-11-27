"""Analytical forward FLOP estimates, including both backbones and latent passes.

Counts dense multiply-adds as two FLOPs. Omits normalization, activations,
softmax, indexing, and optimizer work; this is an estimate, not hardware profiling.
"""
from contextvars import ContextVar
from dataclasses import dataclass

CURRENT_COST = ContextVar('hybrid_cost', default=None)


@dataclass
class CostMeter:
    flops: int = 0
    backbone_calls: int = 0
    token_positions: int = 0

    def backbone(self, config, batch, tokens, past):
        width, layers = config.n_embd, config.n_layer
        self.flops += int(24 * layers * batch * tokens * width**2 +
                          4 * layers * batch * tokens * (tokens + past) * width)
        self.backbone_calls += 1
        self.token_positions += batch * tokens

    def dense(self, positions, input_width, output_width):
        self.flops += int(2 * positions * input_width * output_width)


def project_logits(lm, hidden):
    meter = CURRENT_COST.get()
    if meter is not None:
        meter.dense(hidden.numel() // hidden.shape[-1], hidden.shape[-1], lm.config.vocab_size)
    return lm.lm_head(hidden)
