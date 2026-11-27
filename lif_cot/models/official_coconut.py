"""Official Coconut continuous-feedback implementation with common runner APIs.

Training calls the repository's unmodified Coconut.forward. Generation reuses
the final prefill KV cache; its greedy tokens are checked against the original
uncached generator. No Emulator or layer-injection module is present.
"""
import importlib.util
from pathlib import Path

import torch
from torch import nn

from ..cost import CURRENT_COST
from .hybrid import ReasoningOutput
from .implicit import make_lm


class OfficialCoconutReasoner(nn.Module):
    mode = 'coconut'
    student = None
    emulator = None
    gradient_checkpointing = False

    def __init__(self, config, mixture_size=1, mode='coconut', temperature=0.05, pretrained=None):
        super().__init__()
        self.base_model = make_lm(config, pretrained)
        self._capture_cache = False
        self._last_cache = None
        self.base_model.register_forward_hook(self._observe_forward, with_kwargs=True)

    @property
    def lm(self):
        return self.base_model

    def _observe_forward(self, module, args, kwargs, result):
        meter = CURRENT_COST.get()
        if meter is not None:
            value = kwargs.get('inputs_embeds', kwargs.get('input_ids'))
            past = kwargs.get('past_key_values')
            n_past = 0 if past is None else past[0][0].shape[-2]
            meter.backbone(module.config, value.shape[0], value.shape[1], n_past)
            meter.dense(value.shape[0]*value.shape[1], module.config.n_embd, module.config.vocab_size)
        if self._capture_cache:
            self._last_cache = result.past_key_values

    def _core(self):
        if not hasattr(self, '_official_core'):
            source = Path(__file__).resolve().parents[1] / '_vendor' / 'coconut.py'
            spec = importlib.util.spec_from_file_location('lif_cot_official_coconut', source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            core = module.Coconut(self.base_model, self.latent_id, self.start_id, self.end_id, self.eos_id)
            # The core aliases this same registered backbone; don't duplicate state keys.
            object.__setattr__(self, '_official_core', core)
        return self._official_core

    def resize_tokens(self, tokenizer, original_vocabulary):
        self.base_model.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            reference = tokenizer.convert_tokens_to_ids('<<')
            for i in range(original_vocabulary, len(tokenizer)):
                self.lm.transformer.wte.weight[i].copy_(self.lm.transformer.wte.weight[reference])
        self.latent_id = tokenizer.convert_tokens_to_ids('<|latent|>')
        self.start_id = tokenizer.convert_tokens_to_ids('<|start-latent|>')
        self.end_id = tokenizer.convert_tokens_to_ids('<|end-latent|>')
        self.eos_id = tokenizer.eos_token_id

    def configure_token_ids(self, architecture):
        self.start_id, self.end_id, self.latent_id = architecture['special_token_ids']
        self.eos_id = architecture['eos_token_id']

    def set_strategy(self, strategy):
        self.requires_grad_(True)

    def forward(self, input_ids, attention_mask, seed_positions=None, latent_positions=(), labels=None,
                retain_thought_grad=False):
        if self.gradient_checkpointing:
            raise ValueError('Official Coconut keeps differentiable KV caches; disable gradient checkpointing.')
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None].expand(input_ids.shape[0], -1)
        output = self._core()(input_ids, attention_mask, input_ids if labels is None else labels, positions)
        return ReasoningOutput(output.logits, output.loss if labels is not None else None, [])

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, seed_positions=None, latent_positions=(), max_new_tokens=128,
                 eos_token_id=50256, stop_eos_count=1, use_cache=True):
        if input_ids.shape[0] != 1 or not attention_mask.bool().all():
            raise ValueError('Generation requires one unpadded question.')
        cap = min(max_new_tokens, self.lm.config.n_positions-input_ids.shape[1])
        if cap <= 0:
            raise ValueError('No output context positions remain.')
        self._capture_cache = True
        try:
            initial = self(input_ids, attention_mask)
            logits, past = initial.logits[:, -1], self._last_cache
            generated, eos_count = [], 0
            for index in range(cap):
                token = logits.argmax(-1, keepdim=True)
                value = int(token.item())
                generated.append(value)
                eos_count += value == eos_token_id
                if eos_count >= stop_eos_count or index+1 == cap:
                    break
                output = self.base_model(input_ids=token, past_key_values=past, use_cache=True)
                logits, past = output.logits[:, -1], output.past_key_values
            return generated
        finally:
            self._capture_cache = False
            self._last_cache = None
