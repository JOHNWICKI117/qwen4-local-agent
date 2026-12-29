"""Run python -I -B examples/demo.py. No model, network, or external packages."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from call_limit import RequestHub
from result_view import bounded_text


class FakeTool:
    settings = {"max_result_chars": 9500}

    def __init__(self):
        self.executed = []

    def call(self, name, arguments, cancel=None):
        self.executed.append(arguments["id"])
        return {"ok": True, "text": "done"}


def check_budget():
    tool = FakeTool()
    request = RequestHub(tool, limit=160)
    attempts = 173
    for i in range(attempts):
        result = request.call("demo__ping", {"id": i})
        if result["ok"] != (i < request.limit):
            raise RuntimeError(f"Unexpected admission at call {i + 1}")
    if tool.executed != list(range(request.limit)):
        raise RuntimeError("Wrong calls reached the fake tool")
    print(f"Budget: {attempts} requested, {len(tool.executed)} executed, "
          f"{attempts - len(tool.executed)} blocked")


def check_pages():
    cap = 1200
    columns = {"headers": ["FY2026", "FY2025", "FY2024"], "unit": "USD millions"}
    rows = [{"label": f"Item {i}", "values": [str(3000 + i), f"({2000 + i})", str(-1000 - i)]}
            for i in range(121)]
    source = "https://example.org/synthetic"
    recovered = []
    offset = pages = 0
    while offset is not None:
        # A local fixture stands in for a provider returning the remaining rows.
        doc = {"url": source, "offset": offset, "next_offset": None,
               "tables": [dict(columns, rows=rows[offset:])]}
        text = bounded_text(json.dumps(doc), cap, name="web__open_url")
        page = json.loads(text)
        table, = page["tables"]
        if len(text) > cap or page["url"] != source or page["offset"] != offset:
            raise RuntimeError("Invalid page size, source, or offset")
        if any(table[k] != v for k, v in columns.items()) or not table["rows"]:
            raise RuntimeError("Lost headers, units, or complete rows")
        recovered.extend(table["rows"])
        pages += 1
        offset = page.get("next_offset")
        if offset is not None and not (offset == len(recovered) < len(rows)):
            raise RuntimeError("Invalid continuation offset")
    if pages < 2 or recovered != rows:
        raise RuntimeError("Lost or changed rows, signs, or column alignment")
    print(f"Table: {len(recovered)}/{len(rows)} rows recovered across {pages} pages "
          f"({cap} characters max per page)")
    print("First row:", ", ".join(columns["headers"]), "|", columns["unit"], "|",
          ", ".join(recovered[0]["values"]))


if __name__ == "__main__":
    print("Offline demo with a fake tool and synthetic data")
    check_budget()
    check_pages()
