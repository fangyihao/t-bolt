"""Method-neutral model construction and Hugging Face checkpoint loading."""
from typing import Any, Optional
import math
import torch
from .model_config import ModelConfig
from .model_common import DepthCausalLM, _hf_from_pretrained
from .tbolt_model import TBoltForCausalLM
from .dense_model import DenseForCausalLM
from .mor_model import MoRForCausalLM
from .anira_model import ANIRAForCausalLM
from .ponderlm3_model import PonderLM3ForCausalLM
from .buddy_model import BUDDYForCausalLM
from .tloopformer_model import TLoopFormerForCausalLM
from .xmod_model import XMoDForCausalLM

MODEL_CLASSES = {"tbolt": TBoltForCausalLM, "dense": DenseForCausalLM, "mor": MoRForCausalLM, "anira": ANIRAForCausalLM, "ponderlm3": PonderLM3ForCausalLM, "buddy": BUDDYForCausalLM, "tloopformer": TLoopFormerForCausalLM, "xmod": XMoDForCausalLM}

def build_model(base, config, model_layer_path=None):
    config.validate()
    return MODEL_CLASSES[config.method](base, config, model_layer_path=model_layer_path)

def load_pretrained_model(model_name: str, config: ModelConfig,
                    torch_dtype: Optional[torch.dtype] = None,
                    attn_implementation: Optional[str] = None,
                    model_layer_path: Optional[str] = None,
                    trust_remote_code: bool = False,
                    **kwargs: Any) -> "DepthCausalLM":
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as e:
        raise RuntimeError("Install the shared runtime: pip install -r requirements.txt") from e
    load_kwargs = dict(kwargs)
    if torch_dtype is not None:
        load_kwargs["dtype"] = torch_dtype
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation
    if trust_remote_code:
        load_kwargs["trust_remote_code"] = True
    config.validate()
    if config.initialization == "random":
        from transformers import AutoConfig
        backbone_config = _hf_from_pretrained(AutoConfig.from_pretrained, model_name,
                                     token=kwargs.get("token"), trust_remote_code=trust_remote_code)
        if config.initialization_recipe == "ponderlm2":
            if backbone_config.model_type != "llama":
                raise ValueError("The shared ponderlm2 scratch recipe requires a Llama backbone")
            backbone_config.initializer_range = math.sqrt(2.0 / (5 * backbone_config.hidden_size))
            backbone_config.rms_norm_eps = 0.1
            backbone_config.tie_word_embeddings = False
        if config.initialization_std is not None:
            backbone_config.initializer_range = config.initialization_std
        init_kwargs = {k: v for k, v in load_kwargs.items()
                       if k in {"dtype", "attn_implementation", "trust_remote_code"}}
        base = AutoModelForCausalLM.from_config(backbone_config, **init_kwargs)
        if config.initialization_recipe == "ponderlm2":
            # Same selectable recipe for every peer model. FP32 sampling, then
            # cast; attention/MLP residual outputs use the predecessor's scale.
            with torch.no_grad():
                for name, module in base.named_modules():
                    if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                        std = backbone_config.initializer_range
                        if name.endswith((".self_attn.o_proj", ".mlp.down_proj")):
                            std /= math.sqrt(2.0 * backbone_config.num_hidden_layers)
                        sample = torch.empty_like(module.weight, dtype=torch.float32)
                        torch.nn.init.trunc_normal_(sample, std=std, a=-3*std, b=3*std)
                        if isinstance(module, torch.nn.Embedding) and module.padding_idx is not None:
                            sample[module.padding_idx].zero_()
                        module.weight.copy_(sample)
                        if isinstance(module, torch.nn.Linear) and module.bias is not None:
                            module.bias.zero_()
        elif config.initialization_std is not None:
            # One shared scratch recipe for all methods. Initialize in FP32,
            # as upstream does before casting its model to the training dtype.
            # Deduplicate tied embedding/head parameters; preserve weight tying.
            initialized = set()
            with torch.no_grad():
                for module in base.modules():
                    if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                        weight = module.weight
                        if id(weight) not in initialized:
                            sample = torch.empty_like(weight, dtype=torch.float32).normal_(0, config.initialization_std)
                            weight.copy_(sample)
                            initialized.add(id(weight))
                        if isinstance(module, torch.nn.Linear) and module.bias is not None:
                            module.bias.zero_()
    else:
        base = _hf_from_pretrained(AutoModelForCausalLM.from_pretrained, model_name, **load_kwargs)
    return build_model(base, config, model_layer_path=model_layer_path)
