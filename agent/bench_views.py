"""Offline standard-library check and CPU benchmark for bounded_text.

Run next to result_view.py with Python 3.10+:
    python -B bench_views.py
    python -B bench_views.py --baseline path/to/trusted/previous/result_view.py

Only use a trusted local Python file as a baseline: importing it runs its code.
No model, network access or external fixtures are needed. Timings cover one
call on an already serialized string, excluding fixture generation and checks.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns

SEEDS = (763219, 552665)


def load(name, path):
    source = path.resolve(strict=True)
    if source.suffix != ".py" or not source.is_file():
        raise ValueError(f"Expected a trusted Python module for {name}")
    spec = importlib.util.spec_from_file_location("_bench_" + name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(name, "sha256", hashlib.sha256(source.read_bytes()).hexdigest())
    return module.bounded_text


def serialize(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def table(groups, rows):
    return {
        "url": "https://example.org/t", "offset": 811,
        "tables": [
            {"headers": ["日期", "2026", "2025"], "unit": "元", "rows": [
                {"row": j, "label": f"文本|x<> {i}-{j}", "values": ["x", "(-.05)", "33144"]}
                for j in range(rows)
            ]} for i in range(groups)
        ],
        "next_offset": 811 + groups * rows,
    }


def text(count):
    return dict(url="https://example.org/p", start=815,
                content='中<>文" 🏷️  123.67 USD。\\abc\n' * count,
                next_offset=None, query="ab", position=912)


def samples(seed):
    rng = random.Random(seed)
    for i in range(350):
        doc = (table(rng.randrange(1, 5), rng.randrange(1, 35))
               if i % 2 else text(rng.randrange(1, 140)))
        if i % 4 == 1:
            doc = dict(issuer="q", report=doc)
        if i % 7 == 0:
            doc = dict(items=[{"key": "🦊"}] * 60)
        for cap in (rng.randrange(2, 3250), 190, 500, 1200):
            yield doc, cap


def validate(doc, cap, functions, label):
    raw = serialize(doc)
    result = functions["current"](raw, cap)
    if len(result) > cap:
        raise AssertionError(f"{label}: exceeded {cap} characters")
    if "baseline" in functions and functions["baseline"](raw, cap) != result:
        raise AssertionError(f"{label}: serialized output differs at cap={cap}")
    decoded = json.loads(result)
    src = doc.get("report", doc)
    view = decoded.get("report", decoded)
    if "url" in view and view["url"] != src.get("url"):
        raise AssertionError(f"{label}: source mismatch")
    if "content" in view:
        start = view["start"] - src["start"]
        end = view.get("end", view["start"] + len(view["content"])) - src["start"]
        if start < 0 or view["content"] != src["content"][start:end]:
            raise AssertionError(f"{label}: text offset mismatch")
    if "tables" in view:
        n = 0
        for i, part in enumerate(view["tables"]):
            source = src["tables"][i]
            kept = len(part["rows"])
            if part != dict(source, rows=source["rows"][:kept]) or not kept:
                raise AssertionError(f"{label}: changed row, unit or header")
            if kept < len(source["rows"]) and i != len(view["tables"]) - 1:
                raise AssertionError(f"{label}: discontinuous row prefix")
            n += kept
        if view["next_offset"] != src["offset"] + n:
            raise AssertionError(f"{label}: table cursor mismatch")
    return raw, view


def benchmark(functions, label, doc, cap, required_key):
    raw, view = validate(doc, cap, functions, label)
    if not view.get(required_key):
        raise AssertionError(f"{label}: benchmark omitted the evidence")
    values = {name: [] for name in functions}
    repeats = 30
    for i in range(7):
        order = list(functions)
        if i % 2:
            order.reverse()
        for name in order:
            fn = functions[name]
            start = perf_counter_ns()
            for _ in range(repeats):
                fn(raw, cap)
            values[name].append((perf_counter_ns() - start) / repeats / 1000)
    elapsed = {k: median(v) for k, v in values.items()}
    detail = " ".join(f"{k}={v:.2f}" for k, v in elapsed.items())
    if "baseline" in elapsed:
        detail += f" time_change={elapsed['current']/elapsed['baseline']-1:+.1%}"
    print(f"{label} chars={len(raw)} cap={cap} median_us={detail}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Trusted original result_view.py file")
    parser.add_argument("--module", type=Path, default=Path(__file__).with_name("result_view.py"),
                        help="Current module, default is adjacent result_view.py")
    args = parser.parse_args()
    print(f"Python {sys.version.split()[0]}, 7 batches of 30 calls, alternating order")
    functions = {}
    if args.baseline:
        functions["baseline"] = load("baseline", args.baseline)
    functions["current"] = load("current", args.module)
    for seed in SEEDS:
        count = 0
        for count, (doc, cap) in enumerate(samples(seed), start=1):
            validate(doc, cap, functions, f"seed={seed} sample={count}")
        print(f"seed={seed} passed={count} baseline_checked={bool(args.baseline)}")
    benchmark(functions, "table-51", table(3, 17), 1200, "tables")
    benchmark(functions, "text-7208", text(245), 1200, "content")
    benchmark(functions, "uncut", table(3, 17), 9500, "tables")


if __name__ == "__main__":
    main()
