"""Residual-stream capture at chosen positions, plus the model's own next-token
behaviour at those positions.

Layer indexing matches jlens: layer l = output of decoder block l.
"""

from __future__ import annotations

import torch
from jlens import ActivationRecorder
from tqdm.auto import tqdm

from src.models import Loaded


@torch.no_grad()
def last_token_residuals(
    m: Loaded,
    prompts: list[str],
    layers: list[int] | None = None,
    *,
    track_token: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Residuals at the final prompt position (the decision point).

    Returns:
        resid: [n_prompts, n_layers, d_model] fp32 on CPU, layers in sorted order.
        p_token: [n_prompts] model probability of `track_token` as the next
            token (None if not requested).
    """
    layers = sorted(range(m.lm.n_layers) if layers is None else layers)
    resid, probs = [], []
    for prompt in tqdm(prompts, desc="residuals", leave=False):
        # Chat-template strings already contain their special tokens; Qwen has no BOS.
        ids = m.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(m.device)
        with ActivationRecorder(m.lm.layers, at=layers) as rec:
            out = m.hf(input_ids=ids, use_cache=False)
            resid.append(torch.stack([rec.activations[l][0, -1].float().cpu() for l in layers]))
        if track_token is not None:
            probs.append(out.logits[0, -1].float().softmax(-1)[track_token].item())
    p = torch.tensor(probs) if track_token is not None else None
    return torch.stack(resid), p
