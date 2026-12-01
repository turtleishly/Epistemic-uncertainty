"""Load a model together with its pre-fitted Jacobian lens.

Lenses come from Neuronpedia's Hub repo (fitted with Anthropic's `jlens` on
WikiText, bf16, ~500-1000 contexts of 128 tokens). Both the model and the lens
go through the HF cache, which on Modal lives on the shared models volume.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import jlens
import torch
import transformers

LENS_REPO = "neuronpedia/jacobian-lens"

# name -> (HF model id, lens path inside LENS_REPO)
MODELS: dict[str, tuple[str, str]] = {
    "qwen3-1.7b": (
        "Qwen/Qwen3-1.7B",
        "qwen3-1.7b/jlens/Salesforce-wikitext/Qwen3-1.7B_jacobian_lens.pt",
    ),
    "qwen3-14b": (
        "Qwen/Qwen3-14B",
        "qwen3-14b/jlens/Salesforce-wikitext/Qwen3-14B_jacobian_lens.pt",
    ),
}


@dataclass
class Loaded:
    name: str
    hf: transformers.PreTrainedModel
    tok: transformers.PreTrainedTokenizerBase
    lm: jlens.HFLensModel  # jlens wrapper: .layers, .unembed(), .n_layers, .d_model
    lens: jlens.JacobianLens  # .jacobians[layer] -> [d_model, d_model] (fp32, CPU)

    @property
    def device(self) -> torch.device:
        return self.lm.input_device


def load(name: str, *, dtype: torch.dtype = torch.bfloat16, device: str = "cuda") -> Loaded:
    """Load model + tokenizer + lens for one of the entries in MODELS."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; options: {sorted(MODELS)}")
    hf_id, lens_file = MODELS[name]
    token = os.environ.get("HF_TOKEN")

    tok = transformers.AutoTokenizer.from_pretrained(hf_id, token=token)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        hf_id, dtype=dtype, device_map=device, token=token
    )
    # Note: from_hf freezes all params (requires_grad=False) and puts the model in eval().
    lm = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained(LENS_REPO, filename=lens_file)

    if lens.d_model != lm.d_model:
        raise ValueError(f"lens d_model {lens.d_model} != model d_model {lm.d_model}")
    print(f"Loaded {hf_id}: {lm}\n  {lens}")
    return Loaded(name=name, hf=hf, tok=tok, lm=lm, lens=lens)
