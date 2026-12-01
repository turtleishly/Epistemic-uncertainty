"""Reverse Jacobian lens: residual-stream directions that the lens reads as a token.

The forward lens at layer l is

    lens_l(h) = W_U @ norm(J_l @ h)

where norm is the final RMSNorm (weight gamma). Ignoring the RMS scale (a
positive per-position scalar), the logit for token t is linear in h:

    logit_t(h) ~ (gamma * W_U[t]) . (J_l @ h) = (J_l^T (gamma * W_U[t])) . h

So the "reverse lens" direction for token t at layer l is

    v_l(t) = J_l^T u(t),   u(t) = gamma * W_U[t]   (minus a baseline, see below)

i.e. the direction in layer-l residual space that most increases the lens's
logit for t. For tool calls, t = `<tool_call>`, which Qwen3 emits as a single
special token at the start of every call.

Baseline: softmax is invariant to adding the same amount to every logit, so
the raw u(t) contains a component that just shifts all logits. Subtracting the
mean unembedding row ("mean") removes it; passing a token id as `baseline`
gives a contrast direction, e.g. `<tool_call>` vs the usual first answer token.
"""

from __future__ import annotations

import torch

from src.models import Loaded

TOOL_CALL_TOKEN = "<tool_call>"


def token_id(m: Loaded, token: str) -> int:
    """Id of a token that must exist as a single vocab entry (e.g. '<tool_call>')."""
    tid = m.tok.convert_tokens_to_ids(token)
    if tid is None or tid == m.tok.unk_token_id:
        raise ValueError(f"{token!r} is not a single token in this vocab")
    return tid


def _final_norm_weight(m: Loaded) -> torch.Tensor:
    w = m.lm._final_norm.weight.float()
    # Gemma-style RMSNorm scales by (1 + weight); Qwen/Llama scale by weight.
    if "gemma" in m.hf.config.model_type:
        w = 1.0 + w
    return w


@torch.no_grad()
def readout_vector(m: Loaded, tid: int, baseline: str | int | None = "mean") -> torch.Tensor:
    """u(t) in final-layer (pre-norm) residual space: gamma * (W_U[t] - baseline)."""
    W_U = m.lm._lm_head.weight.float()  # [vocab, d_model]
    row = W_U[tid]
    if baseline == "mean":
        row = row - W_U.mean(0)
    elif isinstance(baseline, int):
        row = row - W_U[baseline]
    elif baseline is not None:
        raise ValueError(f"baseline must be 'mean', a token id, or None; got {baseline!r}")
    return (_final_norm_weight(m) * row).cpu()


@torch.no_grad()
def reverse_lens_directions(
    m: Loaded,
    tid: int,
    *,
    baseline: str | int | None = "mean",
    normalize: bool = True,
) -> dict[int, torch.Tensor]:
    """v_l = J_l^T u(t) for every layer the lens was fitted at. fp32, CPU, [d_model] each."""
    u = readout_vector(m, tid, baseline)
    dirs = {}
    for layer in m.lens.source_layers:
        v = m.lens.jacobians[layer].T @ u
        dirs[layer] = v / v.norm() if normalize else v
    return dirs


def logit_lens_direction(m: Loaded, tid: int, baseline: str | int | None = "mean") -> torch.Tensor:
    """Baseline without the Jacobian (J = I): the same u(t) at every layer, normalized."""
    u = readout_vector(m, tid, baseline)
    return u / u.norm()


def stack(dirs: dict[int, torch.Tensor]) -> tuple[list[int], torch.Tensor]:
    """dict layer -> [d] into (layers, [n_layers, d])."""
    layers = sorted(dirs)
    return layers, torch.stack([dirs[l] for l in layers])


@torch.no_grad()
def self_readout_rank(m: Loaded, dirs: dict[int, torch.Tensor], tid: int, scale: float = 50.0) -> dict[int, int]:
    """Sanity check: push each direction through the forward lens and report the
    rank of `tid` among all tokens (0 = top). `scale` sets the residual norm fed in
    (the RMSNorm makes the result nearly scale-invariant, so this barely matters)."""
    ranks = {}
    for layer, v in dirs.items():
        h = (v / v.norm() * scale).to(m.device)
        logits = m.lm.unembed(m.lens.transport(h, layer)).float()
        ranks[layer] = int((logits > logits[tid]).sum())
    return ranks
