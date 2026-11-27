"""Teacher, mind-reading Student, and layer-recurrent Emulator from 2023 v1.

The lexical mixture uses the official code's shared component embedding as
both categorical projection and component embedding. During distillation the
component is teacher-forced; coupling uses a low-temperature soft mixture.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from ..cost import CURRENT_COST, project_logits
from .backbone import run_backbone


def make_lm(config, pretrained=None):
    if pretrained:
        return GPT2LMHeadModel.from_pretrained(pretrained, local_files_only=True)
    return GPT2LMHeadModel(GPT2Config.from_dict(config) if isinstance(config, dict) else config)


def causal_loss(logits, labels):
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                           labels[:, 1:].reshape(-1), ignore_index=-100)


class Teacher(nn.Module):
    def __init__(self, config, pretrained=None):
        super().__init__()
        self.base_model = make_lm(config, pretrained)

    def forward(self, input_ids, attention_mask=None, labels=None, gradient_checkpointing=False):
        output = run_backbone(self.base_model.transformer,
                              self.base_model.transformer.wte(input_ids), attention_mask,
                              gradient_checkpointing=gradient_checkpointing)
        logits = project_logits(self.base_model, output.hidden)
        return logits, None if labels is None else causal_loss(logits, labels)

    @torch.no_grad()
    def extract(self, input_ids, first_positions, second_positions, delta=2, attention_mask=None):
        """Return normalized layer targets[L][B,d] and lexical targets[B,L]."""
        length = int(second_positions.max()) + 1
        ids = input_ids[:, :length]
        visible = torch.arange(length, device=ids.device)[None] <= second_positions[:, None]
        if attention_mask is not None:
            visible &= attention_mask[:, :length].bool()
        output = run_backbone(self.base_model.transformer, self.base_model.transformer.wte(ids),
                              visible, collect_states=True)
        layers = len(output.pre_layer_states)
        spacing = ((second_positions - first_positions).float() / max(layers - 1, 1)
                   if delta == 'dynamic' else torch.full_like(first_positions, float(delta), dtype=torch.float))
        indices = torch.round(first_positions[:, None] + spacing[:, None] *
                              torch.arange(layers, device=ids.device)[None]).long()
        indices = torch.minimum(indices, second_positions[:, None])
        rows = torch.arange(ids.shape[0], device=ids.device)
        targets = [F.layer_norm(hidden[rows, indices[:, layer]].float(),
                               (hidden.shape[-1],), eps=1e-5)
                   for layer, hidden in enumerate(output.pre_layer_states)]
        return targets, ids.gather(1, indices)


class Student(nn.Module):
    def __init__(self, config, pretrained=None):
        super().__init__()
        self.base_model = make_lm(config, pretrained)
        cfg = self.base_model.config
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.ReLU(),
                                                 nn.Linear(4 * cfg.n_embd, cfg.n_embd))
                                   for _ in range(cfg.n_layer)])

    def project(self, states):
        meter = CURRENT_COST.get()
        if meter is not None:
            for state in states:
                meter.flops += int(16 * state.shape[0] * state.shape[-1]**2)
        return [mlp(state.to(next(mlp.parameters()).dtype)) for mlp, state in zip(self.mlps, states, strict=True)]

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, events=(),
                labels=None, gradient_checkpointing=False, past_key_values=None, use_cache=False):
        if inputs_embeds is None:
            inputs_embeds = self.base_model.transformer.wte(input_ids)
        output = run_backbone(self.base_model.transformer, inputs_embeds, attention_mask,
                              injections=events, gradient_checkpointing=gradient_checkpointing,
                              past_key_values=past_key_values, use_cache=use_cache)
        logits = project_logits(self.base_model, output.hidden)
        return logits, output, None if labels is None else causal_loss(logits, labels)


class Emulator(nn.Module):
    def __init__(self, config, mixture_size=1, temperature=0.05, pretrained=None):
        super().__init__()
        self.base_model = make_lm(config, pretrained)
        cfg = self.base_model.config
        width = cfg.n_embd
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(2 * width, 4 * width), nn.ReLU(),
                                                 nn.Linear(4 * width, width)) for _ in range(cfg.n_layer)])
        self.mixture_components = nn.Embedding(mixture_size, width)
        self.rnn = nn.LSTM(width, width)
        self.key_proj, self.query_proj = nn.Linear(width, width), nn.Linear(width, width)
        self.out_proj = nn.Linear(2 * width, width)
        self.temperature = temperature

    def forward(self, positions, input_ids=None, inputs_embeds=None, attention_mask=None,
                component_targets=None, history=(), gradient_checkpointing=False):
        """Only visible prefix is accepted. Predict L vectors at explicit positions[B].

        `history` contains the Emulator's own prior layer-input interventions;
        replaying them keeps full-prefix execution causally consistent.
        """
        # cuDNN needs training-mode reserve buffers even when parameters are frozen
        # but gradients must pass through recurrent inputs. This LSTM has no dropout.
        self.rnn.train(torch.is_grad_enabled())
        if inputs_embeds is None:
            inputs_embeds = self.base_model.transformer.wte(input_ids)
        predicted, replay_values, categorical = [], [], []
        recurrent = None
        past_keys, context = None, None
        batch = inputs_embeds.shape[0]
        meter = CURRENT_COST.get()
        if meter is not None:
            width = inputs_embeds.shape[-1]
            layers = len(self.mlps)
            meter.flops += int(48 * layers * batch * width**2)
            if self.mixture_components.num_embeddings > 1:
                meter.flops += int(4 * layers * batch * width * self.mixture_components.num_embeddings)
        rows = torch.arange(batch, device=inputs_embeds.device)

        def layer_update(layer, hidden):
            nonlocal recurrent, past_keys, context
            z = hidden[rows, positions]
            weight = self.mixture_components.weight
            if weight.shape[0] == 1:
                component = weight.expand(batch, -1)
            else:
                scores = z @ weight.to(z.dtype).T
                categorical.append(scores.float())
                if component_targets is not None:
                    component = self.mixture_components(component_targets[:, layer])
                else:
                    component = (scores.float() / self.temperature).softmax(-1).to(weight.dtype) @ weight
            thought = self.mlps[layer](torch.cat((z, component.to(z.dtype)), dim=-1))
            predicted.append(thought)
            if context is None:
                context = torch.zeros_like(thought)
            result, recurrent = self.rnn((thought + context).unsqueeze(0), recurrent)
            result = result.squeeze(0)
            key = self.key_proj(result)
            if past_keys is not None:
                query = self.query_proj(result)
                probabilities = torch.bmm(past_keys, query.unsqueeze(-1)).softmax(1).transpose(1, 2)
                context = torch.bmm(probabilities, past_keys).squeeze(1)
                past_keys = torch.cat((past_keys, key[:, None]), dim=1)
            else:
                past_keys = key[:, None]
            value = self.out_proj(torch.cat((result, context), dim=-1))
            replay_values.append(value)
            changed = hidden.clone()
            changed[rows, positions] = value.to(hidden.dtype)
            return changed

        run_backbone(self.base_model.transformer, inputs_embeds, attention_mask,
                     injections=history, layer_update=layer_update,
                     gradient_checkpointing=gradient_checkpointing)
        return predicted, replay_values, categorical

    @staticmethod
    def distillation_loss(predicted, targets, categorical=(), component_targets=None):
        mse = sum((prediction.float() - target.float()).square().sum(-1).mean() / 2
                  for prediction, target in zip(predicted, targets, strict=True))
        lexical = sum(F.cross_entropy(scores, component_targets[:, layer])
                      for layer, scores in enumerate(categorical)) if categorical else mse.new_zeros(())
        return mse + lexical, {'state_mse': mse.detach(), 'lexical_ce': lexical.detach()}
