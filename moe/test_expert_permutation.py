"""CPU regression and optional benchmark. No files, model weights or GPU required."""
import argparse
import json
import statistics
import time
import unittest

import torch

if __package__:
    from . import ragged, ragged_fast
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ragged
    import ragged_fast


def fixture(batch, length, dim, hidden, seed, *, dtype=torch.float32, strided=False):
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def make(*shape):
        return torch.randn(shape, generator=rng, dtype=dtype, device="cpu") * 0.08

    x = make(batch, length, dim)
    if strided:
        x = make(batch, length, 2 * dim)[:, :, ::2]
    weights = {"ffn_gate_inp.weight": make(256, dim), "ffn_gate_inp_shexp.weight": make(dim)}
    for name in ("gate", "up", "down"):
        rows, cols = (dim, hidden) if name == "down" else (hidden, dim)
        weights[f"ffn_{name}_exps.weight"] = make(256, rows, cols)
        weights[f"ffn_{name}_shexp.weight"] = make(rows, cols)
    return x, weights, make(batch, length, dim)


class PermutationTest(unittest.TestCase):
    def test_inverse(self):
        rng = torch.Generator(device="cpu").manual_seed(31)
        for n in (0, 1, 8, 265, 3320, 20000):
            for ids in (torch.randint(256, (n,), generator=rng), torch.zeros(n, dtype=torch.long)):
                order = ids.argsort(stable=True)
                inv = ragged_fast._inverse_permutation(order)
                self.assertTrue(torch.equal(inv, order.argsort()))
                self.assertTrue(torch.equal(order[inv], torch.arange(n)))

    def test_equivalence(self):
        # Repeated IDs, skewed and tied routers, strided inputs, frozen weights.
        for i, (b, t, dim, h, dtype, skew, frozen) in enumerate([
            (1, 1, 16, 7, torch.float32, "none", False),
            (2, 23, 32, 19, torch.float32, "none", False),
            (3, 31, 64, 32, torch.float32, "skew", False),
            (2, 9, 32, 8, torch.float64, "tie", False),
            (1, 128, 64, 32, torch.float32, "none", True),
            (4, 128, 128, 32, torch.float32, "none", False),
        ]):
            with self.subTest(case=i):
                x, weights, dy = fixture(b, t, dim, h, 210 + i, dtype=dtype, strided=(i == 1))
                x.requires_grad_()
                if not frozen:
                    for value in weights.values():
                        value.requires_grad_()
                router = None
                if skew == "skew":
                    router = lambda a: a + torch.arange(256, dtype=a.dtype)
                elif skew == "tie":
                    router = lambda a: a * 0
                variables = [x] + ([] if frozen else list(weights.values()))

                def run(fn):
                    routes = []
                    saved = ragged.Segments.capture
                    try:
                        ragged.Segments.capture = {}
                        z = fn(x, weights, routes, router=router)
                        grads = torch.autograd.grad(z, variables, dy)
                        return [z.detach(), *routes, *grads], ragged.Segments.capture
                    finally:
                        ragged.Segments.capture = saved

                ref, ref_capture = run(ragged.experts)
                actual, capture = run(ragged_fast.experts)
                for a, b in zip(actual, ref, strict=True):
                    self.assertTrue(torch.equal(a, b), (i, a.shape, float((a-b).abs().max())))
                self.assertEqual(set(capture), set(ref_capture))
                self.assertEqual(len(capture), 0 if frozen else 3)
                for key, (values, delta, sizes) in capture.items():
                    rv, rd, rs = ref_capture[key]
                    self.assertTrue(torch.equal(values, rv))
                    self.assertTrue(torch.equal(delta, rd))
                    self.assertEqual(sizes, rs)


def timed_pair(old, new, first, repeats):
    funcs = {"old": old, "new": new}
    times = {name: [] for name in funcs}
    names = ["old", "new"] if first == "old" else ["new", "old"]
    for _ in range(repeats + 1):
        ref = None
        for name in names:
            start = time.perf_counter_ns()
            result = funcs[name]()
            times[name].append((time.perf_counter_ns() - start) / 1e6)
            if ref is None:
                ref = result
            elif not torch.equal(result, ref):
                raise AssertionError(name)
            del result
        del ref
        names.reverse()
    return {k: {"first_ms": round(v[0], 5), "median_ms": round(statistics.median(v[1:]), 5)}
            for k, v in times.items()}


@torch.no_grad()
def benchmark(first):
    log = {"torch": torch.__version__, "first": first, "threads": torch.get_num_threads()}
    x, w, _ = fixture(4, 128, 128, 32, 902)
    log["forward"] = timed_pair(lambda: ragged.experts(x, w, []),
                                lambda: ragged_fast.experts(x, w, []), first, 20)
    rng = torch.Generator(device="cpu").manual_seed(711)
    for n, d in ((64, 2048), (4096, 2048), (20000, 64)):
        ids = torch.randint(256, (n,), generator=rng)
        order = ids.argsort(stable=True)
        z = torch.randn((n, d), generator=rng)
        log[f"restore_{n}x{d}"] = timed_pair(
            lambda: z[order.argsort()],
            lambda: z.index_select(0, ragged_fast._inverse_permutation(order)), first, 30)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU benchmark unexpectedly initialized CUDA")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=("old", "new"), help="run with this method first")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.bench:
        benchmark(args.bench)
    else:
        unittest.main(argv=["test_expert_permutation"], verbosity=2)
