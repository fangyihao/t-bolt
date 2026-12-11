"""Dense controlled-backbone port. See README_experiments.md for source equivalence."""
from .dense_config import DenseConfig
from .model_common import DepthCausalLM, RoutingStats, tail_sum, masked_mean, token_topk
from .model_outputs import CausalLMResult, causal_ce
from types import SimpleNamespace
import math
import torch
from torch import nn
from torch.nn import functional as F

class DenseForCausalLM(DepthCausalLM):
    """Native Hugging Face causal LM with the shared training return interface."""
    method_name = "dense"

    def forward(self, input_ids=None, attention_mask=None, labels=None, next_token_labels=None, **kwargs):
        if labels is not None and next_token_labels is not None:
            raise ValueError("Supply labels or next_token_labels, not both")
        aligned = next_token_labels is not None
        labels = next_token_labels if aligned else labels
        valid, labels = self._validate_inputs(input_ids, attention_mask, labels, kwargs)
        out = self.base_model(input_ids=input_ids, attention_mask=valid, use_cache=False)
        out.loss = causal_ce(out.logits, next_token_labels=labels) if aligned else causal_ce(out.logits, labels)
        one = out.logits.new_tensor(1.)
        stats = RoutingStats(out.loss*0, one, one,
                              {"routing/logical_block_ratio":1.0,"routing/unique_block_ratio":1.0})
        stats.objective_components = {}
        return CausalLMResult(out, stats, out.loss)

    def set_activation_checkpointing(self, enabled):
        super().set_activation_checkpointing(enabled)
        if enabled:
            self.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            self.base_model.gradient_checkpointing_disable()

    def decoder_usage(self):
        return None
