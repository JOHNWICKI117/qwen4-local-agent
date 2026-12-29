"""Opt-in MoE routing for the standalone short-window PyTorch backend.

The original Segments implementation owns gradient capture and checkpoint
format. Keep this module next to ragged.py to use the same capture state.
"""
import torch
import torch.nn.functional as F

if __package__:
    from .ragged import Segments
else:
    from ragged import Segments


def _inverse_permutation(order):
    """Invert the permutation returned by argsort, NOT repeated expert IDs."""
    positions = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    return torch.empty_like(order).scatter_(0, order, positions)


def experts(y, w, routes, router=None):
    """Compute the same expert projections and reduction in original top-k order."""
    x = y.flatten(0, 1)
    logits = F.linear(x, w["ffn_gate_inp.weight"])
    if router is not None:
        logits = router(logits)
    top, idx = logits.topk(8, -1)
    routes.append(idx.detach())
    prob = top.softmax(-1)
    ids = idx.flatten()
    order = ids.argsort(stable=True)
    counts = ids.bincount(minlength=256).tolist()
    packed = x.index_select(0, order // 8)

    def project(values, name):
        return Segments.apply(values, w["ffn_" + name + "_exps.weight"], counts)

    hidden = F.silu(project(packed, "gate")) * project(packed, "up")
    z = project(hidden, "down")
    # Every destination occurs exactly once. No extra sort or atomic sum.
    # Preserve the original top-k order so the final FP reduction is unchanged.
    restored = z.index_select(0, _inverse_permutation(order)).view(x.size(0), 8, -1)
    weighted = (restored * prob.unsqueeze(-1)).sum(1)

    def shared(values, name):
        return F.linear(values, w["ffn_" + name + "_shexp.weight"])

    sh = shared(F.silu(shared(x, "gate")) * shared(x, "up"), "down")
    scale = (x @ w["ffn_gate_inp_shexp.weight"]).sigmoid().unsqueeze(-1)
    return (weighted + sh * scale).view_as(y)
