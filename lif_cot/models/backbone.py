"""GPT-2 execution with explicit layer-input injection and optional KV caching.

An event is (positions[B], values[L][B,d]); values replace the hidden state
BEFORE each transformer block, matching the v1 official implementation.
"""
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from ..cost import CURRENT_COST


@dataclass
class BackboneOutput:
    hidden: torch.Tensor
    pre_layer_states: list
    past_key_values: tuple | None


def run_backbone(backbone, inputs_embeds, attention_mask=None, position_ids=None,
                 injections=(), layer_update=None, past_key_values=None,
                 use_cache=False, gradient_checkpointing=False, collect_states=False):
    """Return final-normalized [B,T,d] states without computing vocabulary logits."""
    batch, length, _ = inputs_embeds.shape
    past_length = 0 if past_key_values is None else past_key_values[0][0].shape[-2]
    meter = CURRENT_COST.get()
    if meter is not None:
        meter.backbone(backbone.config, batch, length, past_length)
    if gradient_checkpointing and use_cache:
        raise ValueError('Training checkpointing and KV caching cannot be enabled together.')
    if position_ids is None:
        position_ids = torch.arange(past_length, past_length + length, device=inputs_embeds.device)[None]
    hidden = backbone.drop(inputs_embeds + backbone.wpe(position_ids))
    mask = None
    if attention_mask is not None:
        mask = (1 - attention_mask[:, None, None, :].to(hidden.dtype)) * torch.finfo(hidden.dtype).min
    states, cache = [], []
    for layer, block in enumerate(backbone.h):
        if collect_states:
            states.append(hidden)
        for positions, values in injections:
            local = positions - past_length
            valid = (local >= 0) & (local < length)
            rows = torch.arange(batch, device=hidden.device)[valid]
            # Clone before replacement: history values must remain differentiable.
            hidden = hidden.clone()
            hidden[rows, local[valid]] = values[layer][valid].to(hidden.dtype)
        if layer_update is not None:
            hidden = layer_update(layer, hidden)
        layer_past = None if past_key_values is None else past_key_values[layer]
        if gradient_checkpointing and torch.is_grad_enabled():
            def block_forward(value, current_block=block):
                return current_block(value, attention_mask=mask, use_cache=False)[0]
            hidden = checkpoint(block_forward, hidden, use_reentrant=False)
        else:
            result = block(hidden, layer_past=layer_past, attention_mask=mask, use_cache=use_cache)
            hidden = result[0]
            if use_cache:
                cache.append(result[1])
    return BackboneOutput(backbone.ln_f(hidden), states, tuple(cache) if use_cache else None)
