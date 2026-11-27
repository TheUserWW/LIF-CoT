"""Vertical Implicit CoT injection inside horizontal Coconut recurrence."""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..cost import project_logits
from .backbone import run_backbone
from .implicit import Emulator, Student, causal_loss, make_lm


@dataclass
class ReasoningOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None
    thoughts: list


class HybridReasoner(nn.Module):
    """Support hybrid, original implicit, Coconut, and ordinary language baselines.

    Each continuous thought [B,d] is the Student's final-normalized state.
    Student and Emulator retain separate embeddings for text. Continuous inputs
    are shared directly, with no new alignment projection or detached graph.
    """
    def __init__(self, config, mixture_size=1, mode='hybrid', temperature=0.05, pretrained=None):
        super().__init__()
        self.mode = mode
        self.gradient_checkpointing = False
        if mode in ('hybrid', 'implicit'):
            self.student = Student(config, pretrained)
            self.emulator = Emulator(config, mixture_size, temperature, pretrained)
        else:
            self.student = None
            self.emulator = None
            self.base_model = make_lm(config, pretrained)

    @property
    def lm(self):
        return self.student.base_model if self.student is not None else self.base_model

    def set_strategy(self, strategy):
        if strategy not in ('A', 'B', 'C'):
            raise ValueError(strategy)
        if self.student is None:
            for parameter in self.parameters():
                parameter.requires_grad_(True)
            return
        for parameter in self.student.parameters():
            parameter.requires_grad_(strategy in ('A', 'C'))
        for parameter in self.emulator.parameters():
            parameter.requires_grad_(strategy in ('B', 'C'))

    def train(self, mode=True):
        super().train(mode)
        # v1 coupling disables dropout; frozen weights still participate in autograd.
        if self.student is not None:
            self.student.eval()
            self.emulator.eval()
        return self

    def resize_tokens(self, tokenizer, original_vocabulary):
        for lm in ([self.student.base_model, self.emulator.base_model]
                   if self.student is not None else [self.base_model]):
            reference = tokenizer.convert_tokens_to_ids('<<')
            lm.resize_token_embeddings(len(tokenizer))
            with torch.no_grad():
                for token in range(original_vocabulary, len(tokenizer)):
                    lm.transformer.wte.weight[token].copy_(lm.transformer.wte.weight[reference])

    def prepare_reasoning(self, input_ids, attention_mask, seed_positions=None, latent_positions=(),
                          retain_thought_grad=False):
        student_embeddings = self.lm.transformer.wte(input_ids)
        emulator_embeddings = (self.emulator.base_model.transformer.wte(input_ids)
                               if self.emulator is not None else None)
        student_events, emulator_events, thoughts = [], [], []
        if self.mode in ('hybrid', 'implicit') and seed_positions is None:
            raise ValueError('Explicit seed positions are required for implicit reasoning.')
        positions = [] if seed_positions is None else [seed_positions, *latent_positions]
        for index, current in enumerate(positions):
            if self.emulator is None and index == len(latent_positions):
                break
            length = int(current.max()) + 1
            visible = attention_mask[:, :length].bool() & (
                torch.arange(length, device=input_ids.device)[None] <= current[:, None])
            if self.emulator is not None:
                def emulator_step(value, history, position=current, prefix_mask=visible):
                    return self.emulator(position, inputs_embeds=value, attention_mask=prefix_mask,
                                         history=history, gradient_checkpointing=False)

                if self.gradient_checkpointing and torch.is_grad_enabled():
                    # Whole-Emulator recomputation also releases vertical LSTM
                    # reserve buffers across horizontal iterations. Detaching
                    # frozen outputs would save memory but break the hypothesis.
                    predicted, replay, _ = checkpoint(
                        emulator_step, emulator_embeddings[:, :length], tuple(emulator_events),
                        use_reentrant=False)
                else:
                    predicted, replay, _ = emulator_step(emulator_embeddings[:, :length], tuple(emulator_events))
                emulator_events.append((current, replay))
                student_events.append((current, self.student.project(predicted)))
            output = run_backbone(self.lm.transformer, student_embeddings[:, :length], visible,
                                  injections=student_events,
                                  gradient_checkpointing=self.gradient_checkpointing)
            if index < len(latent_positions):
                rows = torch.arange(input_ids.shape[0], device=input_ids.device)
                thought = output.hidden[rows, current]
                if retain_thought_grad and thought.requires_grad:
                    thought.retain_grad()
                thoughts.append(thought)
                following = latent_positions[index]
                student_embeddings = student_embeddings.clone()
                student_embeddings[rows, following] = thought.to(student_embeddings.dtype)
                if emulator_embeddings is not None:
                    emulator_embeddings = emulator_embeddings.clone()
                    emulator_embeddings[rows, following] = thought.to(emulator_embeddings.dtype)
        return student_embeddings, student_events, thoughts

    def forward(self, input_ids, attention_mask, seed_positions=None, latent_positions=(),
                labels=None, retain_thought_grad=False):
        student_embeddings, student_events, thoughts = self.prepare_reasoning(
            input_ids, attention_mask, seed_positions, latent_positions, retain_thought_grad)
        output = run_backbone(self.lm.transformer, student_embeddings, attention_mask,
                              injections=student_events,
                              gradient_checkpointing=self.gradient_checkpointing)
        logits = project_logits(self.lm, output.hidden)
        return ReasoningOutput(logits, None if labels is None else causal_loss(logits, labels), thoughts)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, seed_positions=None, latent_positions=(),
                 max_new_tokens=48, eos_token_id=50256, stop_eos_count=1, use_cache=True):
        """Batch-one deterministic decoding; cache Student text decoding after latent prefill."""
        if input_ids.shape[0] != 1 or not attention_mask.bool().all():
            raise ValueError('Generation expects one unpadded example.')
        available = self.lm.config.n_positions - input_ids.shape[1]
        if available <= 0:
            raise ValueError('The prompt leaves no context positions for generation.')
        max_new_tokens = min(max_new_tokens, available)
        embeddings, events, _ = self.prepare_reasoning(
            input_ids, attention_mask, seed_positions, latent_positions)
        mask = attention_mask
        past = None
        generated, eos_count = [], 0
        for index in range(max_new_tokens):
            output = run_backbone(self.lm.transformer, embeddings, mask,
                                  injections=events if index == 0 or not use_cache else (),
                                  past_key_values=past, use_cache=use_cache)
            token = project_logits(self.lm, output.hidden[:, -1:]).argmax(-1)
            value = int(token.item())
            generated.append(value)
            eos_count += value == eos_token_id
            if eos_count >= stop_eos_count:
                break
            next_embedding = self.lm.transformer.wte(token)
            if use_cache:
                past = output.past_key_values
                embeddings = next_embedding
            else:
                embeddings = torch.cat((embeddings, next_embedding), dim=1)
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
        return generated
