"""Validate CPU MoE routing against a direct, unsorted, per-token reference.

Run next to ragged.py and ragged_fast.py. Optional --bench old and --bench new
rotate the timing order. No training files, model weights, network or GPU needed.
"""
import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F

if __package__:
    from . import ragged, ragged_fast
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ragged
    import ragged_fast


def fixture(batch, length, width, hidden, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def make(*shape):
        values = torch.randn(shape, generator=rng, device="cpu", dtype=torch.float32)
        return (values * 0.15).requires_grad_()

    weights = {
        "ffn_gate_inp.weight": make(256, width),
        "ffn_gate_inp_shexp.weight": make(width),
    }
    for name in ("gate", "up", "down"):
        rows, cols = (width, hidden) if name == "down" else (hidden, width)
        weights[f"ffn_{name}_exps.weight"] = make(256, rows, cols)
        weights[f"ffn_{name}_shexp.weight"] = make(rows, cols)
    # Noncontiguous batch and sequence axes exercise both forward and backward.
    x = make(length, batch, width).transpose(0, 1)
    dy = make(length, batch, width).transpose(0, 1)
    return x, weights, dy


def balanced_router(logits):
    # A cyclic offset straddles the 255 -> 0 boundary. Each block of 32
    # positions covers every expert once while retaining a nonzero gradient.
    n = logits.size(0)
    steps = torch.arange(8, device="cpu")
    ids = (torch.arange(n, device="cpu")[:, None] * 8 + steps + 253) % 256
    offset = torch.zeros_like(logits)
    offset.scatter_(1, ids, (steps.to(logits.dtype) * 0.2 + 8.0).expand(n, -1))
    return logits * 0.05 + offset


def direct(y, w):
    """Compute small fixtures with no sorting or segmented matrix products."""
    x = y.reshape(-1, y.size(-1))
    logits = balanced_router(F.linear(x, w["ffn_gate_inp.weight"]))
    top, idx = logits.topk(8, dim=-1)

    def linear(z, name):
        chosen = w[f"ffn_{name}_exps.weight"][idx]
        return (chosen @ z.unsqueeze(-1)).squeeze(-1)

    hidden = F.silu(linear(x[:, None, :], "gate")) * linear(x[:, None, :], "up")
    z = (linear(hidden, "down") * top.softmax(-1).unsqueeze(-1)).sum(1)

    def shared(v, name):
        return F.linear(v, w[f"ffn_{name}_shexp.weight"])

    shared_z = shared(F.silu(shared(x, "gate")) * shared(x, "up"), "down")
    gate = (x @ w["ffn_gate_inp_shexp.weight"]).sigmoid()[:, None]
    return (z + shared_z * gate).view_as(y), idx


def verify():
    cases = []
    for i, shape in enumerate([(2, 16, 20, 17), (3, 13, 31, 13), (1, 1, 37, 9)]):
        x, w, dy = fixture(*shape, seed=931 + i)

        def run(fn):
            if fn is direct:
                out, idx = direct(x, w)
            else:
                routes = []
                out = fn(x, w, routes, router=balanced_router)
                idx, = routes
            grads = torch.autograd.grad(out, [x, *w.values()], dy)
            return [idx, out.detach(), *grads]

        old = run(ragged.experts)
        new = run(ragged_fast.experts)
        gold = run(direct)
        for a, b in zip(old, new, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        torch.testing.assert_close(gold[0], new[0], atol=0, rtol=0)
        loads = gold[0].flatten().bincount(minlength=256)
        if int(loads.max() - loads.min()) > 1:
            raise AssertionError("unbalanced fixture")
        errors = []
        for actual, expected in zip(new[1:], gold[1:], strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=2e-5)
            errors.append(float((actual - expected).abs().max()))
        cases.append(dict(shape=shape, active=int(loads.count_nonzero()),
                          max_absolute_error=max(errors)))
    return cases


@torch.no_grad()
def benchmark(first):
    result = {}
    order = ("old", "new") if first == "old" else ("new", "old")
    methods = {"old": ragged.experts, "new": ragged_fast.experts}
    for length in (1, 32, 512):
        x, w, _ = fixture(1, length, 128, 32, seed=987)
        times = {k: [] for k in methods}
        for n in range(25):
            values = {}
            for k in (order if n % 2 == 0 else order[::-1]):
                start = time.perf_counter_ns()
                z = methods[k](x, w, [], router=balanced_router)
                times[k].append((time.perf_counter_ns() - start) / 1e6)
                values[k] = z
            if not torch.equal(values["old"], values["new"]):
                raise AssertionError("forward outputs differ")
        result[length] = {
            k: dict(first_ms=round(v[0], 5), median_ms=round(statistics.median(v[1:]), 5))
            for k, v in times.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=("old", "new"), help="time this implementation first")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = dict(torch=torch.__version__, cases=verify())
    if args.bench:
        report.update(first=args.bench, forward=benchmark(args.bench))
    if torch.cuda.is_initialized():
        raise RuntimeError("unexpected CUDA initialization")
    print(json.dumps(report, indent=2))
