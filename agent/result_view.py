"""Bound untrusted, text-only MCP results before prompt assembly.

The unit here is Python characters of serialized text. Token budgeting remains
the caller's job. No files, networking, tool execution or inferred citations.
"""
from __future__ import annotations

import json
import math
import re
from decimal import Decimal, InvalidOperation

_MARKERS = re.compile(r"<(?:\||/?(?:think|tool_call|tool_response|function|parameter|im_start|im_end)(?=[\s=>]))", re.I)
_ATOM = re.compile(r"https?://[^\s<>\"']+|[+\-−$€£¥(]?\d[\d,.:/%)]*(?:[eE][+\-]?\d+)?", re.I)
_META = (
    "url", "source", "source_url", "evidence", "error", "errors", "status",
    "ok", "code", "warning", "limited", "truncated_cell", "unit", "units",
    "issuer", "tag", "requested_tag", "period_end", "form", "exhibit",
    "table_index", "offset", "page", "query", "mode", "match_index",
    "matches", "total", "total_rows", "total_characters", "table_count",
    "matched_tables", "operation", "engine", "via", "index_url", "format",
    "title", "method", "note", "next_step", "path", "line", "column",
    "filename", "name", "version", "yanked", "requires_python", "http",
    "executed", "parsed", "python", "saved", "bytes",
)


def _escape(s):
    # Use JSON escapes, not HTML entities: quoted values round-trip exactly.
    return s.replace("<", r"\u003c").replace(">", r"\u003e")


_ENCODER = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _dump(obj):
    return _escape(_ENCODER.encode(obj))


def _offset(n):
    return type(n) is int and n >= 0


def _fallback(doc, limit, reason):
    out = {"truncated": True}
    if len(_dump(out)) > limit:
        return {}
    # Keep a verified root with its residual, or neither. Never expose a
    # number detached from its operation or use a partial error as a success.
    if not (doc.get("error") or doc.get("errors") or doc.get("ok") is False):
        op = doc.get("operation")
        fields = {"reverse_dcf": ("implied_growth", "residual"),
                  "irr": ("irr", "residual"), "dcf": ("enterprise_value",),
                  "cagr": ("cagr",), "npv": ("npv",)}.get(op) if isinstance(op, str) else None
        if fields and all(type(doc.get(k)) in (int, float) for k in fields):
            values = {k: doc[k] for k in fields}
            if len(_dump(dict(out, operation=op, **values))) <= limit:
                out.update(operation=op, **values)
    for k in ("error", "errors", "status", "ok", "http", "url", "source", "page", "position",
              "table_index", "filename", "line", "column", "executed", "parsed", "version",
              "requires_python", "yanked", "operation", "engine"):
        if k in doc and len(_dump({**out, k: doc[k]})) <= limit:
            out[k] = doc[k]
    if len(_dump({**out, "note": reason})) <= limit:
        out["note"] = reason
    return out


def _prefix(text, n):
    """Never turn part of a number or URL at the cut into a different fact."""
    if n < len(text):
        for m in _ATOM.finditer(text):
            if m.start() >= n:
                break
            if n < m.end():
                return text[:m.start()]
    return text[:n]


def _fit(build, high, limit, measure=None):
    # Only materialize a logarithmic number of prefixes. Include the
    # continuation fields and JSON escaping cost in every measurement.
    best = None
    low = 1
    while low <= high:
        n = (low + high) // 2
        size = measure(n) if measure is not None else len(_dump(build(n)))
        if size <= limit:
            best, low = n, n + 1
        else:
            high = n - 1
    return build(best) if best is not None else None


def _text_view(doc, content, base, wrap, limit, field):
    start = doc.get("start")
    pos = doc.get("position")
    # A long pre-match window must not displace the match itself.
    cut = 0
    if _offset(start) and _offset(pos) and start <= pos < start + len(content):
        if pos - start > limit // 3:
            cut = len(_prefix(content, pos - start))

    def build(n, *, measure=False):
        item = dict(base)
        if "position" in doc:
            item["position"] = pos
        if _offset(start):
            item.update(start=start + cut, end=start + cut + n)
            if doc.get("query"):
                # The next *hit* index is unrelated to the text character offset.
                if "next_offset" in doc:
                    item["next_offset"] = doc["next_offset"]
            else:
                item["next_offset"] = item["end"]
            if n + cut < len(content):
                item["resume_start"] = item["end"]
            elif not doc.get("query"):
                item["next_offset"] = doc.get("next_offset")
        if cut:
            item["omitted_before"] = cut
        item["omitted_chars"] = len(content) - n
        item[field] = "" if measure else content[cut:cut+n]
        return wrap(item)

    # Quoted substring lengths add after removing the two outer quotes.
    # The binary search examines O(limit) characters in total, not one
    # full prefix per probe. Keep all measurement state local to this call.
    previous = encoded = 0

    def measure(n):
        nonlocal previous, encoded
        if n > previous:
            encoded += len(_dump(content[cut+previous:cut+n])) - 2
        else:
            encoded -= len(_dump(content[cut+n:cut+previous])) - 2
        previous = n
        return encoded + len(_dump(build(n, measure=True)))

    obj = _fit(build, min(limit, len(content)-cut), limit, measure)
    if obj is None:
        return None
    view = obj.get("report", obj)
    prefix = _prefix(content[cut:], len(view[field]))
    if not prefix:
        return None
    if _offset(pos) and _offset(start) and not start + cut <= pos < start + cut + len(prefix):
        return None
    obj = build(len(prefix))
    return obj if len(_dump(obj)) <= limit else None


def _rows(tables, base, wrap, limit):
    # Never merge across table indices or apply a header from an adjacent table.
    if not all(isinstance(t, dict) and isinstance(t.get("rows"), list) for t in tables):
        return None
    total = sum(len(t["rows"]) for t in tables)

    def build(n):
        groups = []
        left = n
        for table in tables:
            rows = table["rows"][:left]
            if rows:
                groups.append(dict(table, rows=rows))
                left -= len(rows)
            if not left:
                break
        item = dict(base, tables=groups, omitted_rows=total-n)
        if n < total and _offset(base.get("offset")):
            item["next_offset"] = base["offset"] + n
        return wrap(item)

    # Count each nested row once. An empty group's brackets are already
    # in its encoded size; only commas and complete row bodies are extra.
    # Once these characters alone exceed the cap no longer prefix can fit.
    costs = [0]
    for table in tables:
        if not table["rows"]:
            continue
        size = costs[-1] + (len(costs) > 1) + len(_dump(dict(table, rows=[])))
        for i, row in enumerate(table["rows"]):
            size += bool(i) + len(_dump(row))
            costs.append(size)
            if size > limit:
                break
        if size > limit:
            break

    def measure(n):
        if n >= len(costs):
            return limit + 1
        item = dict(base, tables=[], omitted_rows=total-n)
        if n < total and _offset(base.get("offset")):
            item["next_offset"] = base["offset"] + n
        return len(_dump(wrap(item))) + costs[n]

    return _fit(build, min(total, limit), limit, measure)


def _items(doc, key, base, wrap, limit):
    seq = doc[key]
    cursor = doc.get("next_offset")
    start = doc.get("match_index") if key == "hits" else doc.get("offset")
    if key == "links" and not _offset(start):
        end = cursor if _offset(cursor) else doc.get("total") if "next_offset" in doc and cursor is None else None
        if _offset(end) and end >= len(seq):
            start = end - len(seq)

    def build(n):
        item = dict(base)
        item[key] = seq[:n]
        if n < len(seq):
            item["omitted_" + key] = len(seq)-n
            if key in ("hits", "links") and _offset(start):
                item["next_offset"] = start + n
            elif key == "results":
                item["next_step"] = "检索摘要有省略。请缩小查询或打开已返回的原文。"
        return wrap(item)

    obj = _fit(build, min(len(seq), limit), limit)
    if obj is not None or not isinstance(seq[0], dict):
        return obj
    # A search snippet can be much longer than the URL. Retain the
    # complete citation even when no full hit fits a history excerpt.
    field = {"results": "snippet", "hits": "context", "links": "preview"}.get(key)
    if not field or not isinstance(seq[0].get(field), str):
        return None
    first = build(1)
    item = first.get("report", first)
    item[key] = [{k: v for k, v in seq[0].items() if k != field}]
    item[key][0]["omitted_" + field] = True
    return first if len(_dump(first)) <= limit else None


def _series(data, base, wrap, limit):
    # Deltas and growth rates share a period index. Do not separate them.
    delta, growth = data["delta"], data.get("growth_decimal")
    if not isinstance(growth, list) or len(growth) != len(delta):
        return None

    def build(n):
        return wrap(dict(base, delta=delta[:n], growth_decimal=growth[:n],
                         omitted_periods=len(delta)-n))

    return _fit(build, min(len(delta), limit), limit)


def bounded_document(doc: dict, limit: int, *, name="") -> dict:
    """Return a JSON-safe view without mutating nested source records."""
    if type(limit) is not int or limit < 2:
        raise ValueError("At least two characters are required for a JSON object")
    if len(_dump(doc)) <= limit:
        return doc
    nested = isinstance(doc.get("report"), dict)
    data = doc["report"] if nested else doc
    outer = {k: doc[k] for k in ("issuer", "url", "evidence", "errors", "error", "status") if k in doc}
    if nested and "filings" in doc:
        outer["filings"] = doc["filings"]

    def wrap(view):
        if nested:
            return dict(outer, report=view, truncated=True)
        return view

    meta = {k: data[k] for k in _META if k in data}
    for k in ("followed", "providers", "attempts", "alternatives"):
        if k in data:
            meta[k] = data[k]
    meta["truncated"] = True
    for lean in (False, True):
        if lean:
            if nested and data.get("url"):
                outer.pop("filings", None)
            for k in ("method", "title", "format", "table_count", "matched_tables", "note", "index_url",
                      "followed", "providers", "attempts", "alternatives"):
                meta.pop(k, None)
        obj = None
        if data.get("tables") and isinstance(data["tables"], list):
            obj = _rows(data["tables"], meta, wrap, limit)
        elif isinstance(data.get("delta"), list) and data.get("engine") == "pandas":
            obj = _series(data, meta, wrap, limit)
        elif isinstance(data.get("error"), str) and len(data["error"]) > limit // 2:
            obj = _text_view({}, data["error"], meta, wrap, limit, "error")
        elif isinstance(data.get("content"), str) and data["content"]:
            obj = _text_view(data, data["content"], meta, wrap, limit, "content")
        elif isinstance(data.get("excerpt"), str) and data["excerpt"]:
            obj = _text_view(data, data["excerpt"], meta, wrap, limit, "excerpt")
        else:
            for key in ("hits", "results", "links", "observations", "filings", "items",
                        "files", "declarations", "roots"):
                if isinstance(data.get(key), list) and data[key]:
                    obj = _items(data, key, meta, wrap, limit)
                    break
        if obj is not None:
            view = obj.get("report", obj)
            if "next_offset" in data and not any(k.startswith("omitted_") and v for k, v in view.items()):
                view["next_offset"] = data["next_offset"]
            if len(_dump(obj)) <= limit:
                return obj
    reason = ("原记录过大。请按原网址、表号或关键词缩小范围，勿推断缺失值。"
              if name.startswith("web__") or "url" in data
              else "结果过大。请缩小范围，勿推断缺失值。")
    return _fallback(data, limit, reason)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Ambiguous duplicate keys")
    return obj


def _number(s):
    f = float(s)
    if not math.isfinite(f) or Decimal(str(f)) != Decimal(s):
        raise ValueError("Re-encoding would change this value")
    return f


def _bounded(text, limit, name, ok):
    if type(limit) is not int or limit < 2:
        raise ValueError("At least two characters are required")
    safe = _escape(text) if _MARKERS.search(text) else text
    if len(safe) <= limit:
        return safe, False
    prefix = "error: " if text.startswith("error: ") or not ok else ""
    body = text.removeprefix("error: ")
    cap = limit - len(prefix)
    if cap < 2:
        return "{}", True
    # Never treat damaged JSON or a partial quoted URL as source material.
    if body.lstrip().startswith(("{", "[")):
        try:
            raw = json.loads(body, object_pairs_hook=_unique, parse_float=_number, parse_constant=_number)
            was_list = isinstance(raw, list)
            if was_list:
                raw = {"items": raw}
            obj = bounded_document(raw, cap, name=name)
            encoded = _dump(obj)
            encoded.encode("utf8")
            return prefix + encoded, obj is not raw or was_list
        except (ValueError, TypeError, RecursionError, OverflowError, InvalidOperation):
            obj = _fallback({}, cap, "结构不完整或数值无法无损重编码。请缩小范围后重新读取。")
    else:
        field = "error" if prefix else "excerpt"
        obj = _text_view({}, body, {"truncated": True}, lambda v: v, cap, field)
        if obj is None:
            obj = _fallback({}, cap, "无法安全显示完整片段。请缩小范围。")
    return prefix + _dump(obj), True


def bounded_text(text: str, limit: int, *, name="", ok=True) -> str:
    """Cap serialized text, retaining the native MCP error prefix on failures."""
    return _bounded(text, limit, name, ok)[0]


def bounded_result(result: dict, limit: int, *, name="") -> dict:
    """Apply the model-facing cap to a native text-only MCP call result."""
    text = result.get("text", "")
    if result.get("truncated") and "[... truncated: the tool returned " in text:
        # The transport cut the raw text before we received it. Discard the
        # damaged suffix and never present the broken record as evidence.
        text = _dump(_fallback({}, limit, "工具原始结果已在传输时截断。请缩小范围再试。"))
    clipped, changed = _bounded(text, limit, name, result.get("ok", True))
    out = dict(result, text=clipped, truncated=bool(result.get("truncated") or changed))
    out.setdefault("chars", len(result.get("text", "")))
    if isinstance(result.get("model_content"), list):
        out["model_content"] = [{"type": "text", "text": clipped}] + [
            b for b in result["model_content"] if isinstance(b, dict) and b.get("type") != "text"
        ]
    return out
