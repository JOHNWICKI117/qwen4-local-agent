"""Chunked Gated DeltaNet for the [B,H,T,D] layout in blocks.linear_att.

For row vectors k_i, q_i, v_i and a [Dk,Dv] matrix S per head:
  P_i = exp(logd_i) S_(i-1)
  u_i = beta_i (v_i - k_i P_i)
  S_i = P_i + outer(k_i, u_i)
  y_i = q_i S_i / sqrt(Dk)
No window truncation or detach occurs across chunk boundaries.
"""
import math
import torch
from torch.utils.checkpoint import checkpoint as _checkpoint


def _chunk(q, k, v, logd, beta, state, emit_state):
    # Local prefix sums avoid cancellation from the entire preceding sequence.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v, logd, beta = (x.to(dtype) for x in (q, k, v, logd, beta))
    prefix = logd.cumsum(-1)
    # Mask the upper triangle BEFORE exponentiating to avoid exp(large positive).
    decay = (prefix[..., :, None] - prefix[..., None, :]).tril().exp().tril()
    kt = k.transpose(-1, -2)
    b = beta.unsqueeze(-1)
    # Eliminate earlier corrections u_j with a unit lower triangular solve.
    lower = ((k @ kt) * decay * b).tril(-1)
    if state is not None:
        carry = prefix.exp().unsqueeze(-1)
        v = v - (k @ state) * carry
    u = torch.linalg.solve_triangular(lower, b*v, upper=False, unitriangular=True)
    y = ((q @ kt) * decay) @ u
    if state is not None:
        y = y + (q @ state) * carry
    y = y / math.sqrt(q.shape[-1])
    if not emit_state:
        return y, None
    out_state = kt @ (decay[..., -1, :, None] * u)
    if state is not None:
        out_state = out_state + state * carry[..., -1:, :]
    return y, out_state


def solve(q, k, v, logd, beta, *, chunk_size=64, initial_state=None,
          return_state=False, checkpoint=False):
    """Differentiable finite-log-decay recurrence, with optional checkpointing.

    q and k: [B,H,T,Dk], v: [B,H,T,Dv], logd and beta: [B,H,T].
    q, k and v use the same dtype. Gates can be float32 for half inputs.
    Inputs include normalized keys, log decays and post-sigmoid update weights.
    State: [B,H,Dk,Dv], defaults to zero. Returns y or (y, final_state),
    both in v.dtype. Internal carries always retain fp32 or fp64 precision.
    Peak pairwise tensor extent is chunk_size x chunk_size per head.
    checkpoint=True retains boundary states but recomputes chunk internals
    during backward. This is a compute/memory tradeoff for long training runs.
    """
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer')
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError('expected q,k [B,H,T,Dk] and v [B,H,T,Dv]')
    if beta.shape != q.shape[:3] or logd.shape != q.shape[:3]:
        raise ValueError('expected logd and beta [B,H,T]')
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError('q,k,v must have the same dtype')
    shape = (*q.shape[:2], q.shape[-1], v.shape[-1])
    if initial_state is not None and initial_state.shape != shape:
        raise ValueError('initial_state must have shape [B,H,Dk,Dv]')
    tensors = (q, k, v, logd, beta) + (() if initial_state is None else (initial_state,))
    if any(not t.is_floating_point() or t.device != q.device for t in tensors):
        raise TypeError('all inputs must be floating tensors on one device')
    length = q.shape[2]
    if length == 0:
        state = v.new_zeros(shape) if initial_state is None else initial_state.to(v.dtype)
        return (v, state) if return_state else v
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    state = None if initial_state is None else initial_state.to(dtype)
    recompute = checkpoint and torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
    output = []
    with torch.autocast(device_type=q.device.type, enabled=False):
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            args = (q[:,:,start:end], k[:,:,start:end], v[:,:,start:end],
                    logd[:,:,start:end], beta[:,:,start:end], state, end < length or return_state)
            if recompute:
                y, state = _checkpoint(_chunk, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                y, state = _chunk(*args)
            output.append(y.to(v.dtype))
        result = output[0] if len(output) == 1 else torch.cat(output, dim=2)
    return (result, state.to(v.dtype)) if return_state else result
