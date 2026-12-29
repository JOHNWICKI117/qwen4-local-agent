"""Run with .compute-venv/Scripts/python.exe -I -B test_python_compute.py for a real MCP test."""
import json
import math
from pathlib import Path
import subprocess
import sys


def request(i, method, **params):
    return {"id": i, "jsonrpc": "2.0", "method": method, "params": params}


def operation(i, op, **kwargs):
    return request(i, "tools/call", name="python_compute", arguments={"operation": op, **kwargs})


def run():
    dcf = dict(fcf=100, years=5, wacc=0.10, terminal_growth=0.03)
    good = [
        request(1, "initialize"), request(2, "tools/list"),
        operation(3, "stats", values=[1, 2, 3]),
        operation(4, "solve", values=[1, -3, 2]),
        operation(5, "series", values=[100, 110, 121, 0, 4]),
        operation(6, "reverse_dcf", target=2000, **dcf),
        operation(7, "dcf", growth=0.10, **dcf),
        operation(8, "cagr", years=2, values=[100, 121]),
        operation(9, "npv", rate=0.1, values=[-100, 0, 121]),
        operation(10, "irr", values=[-100, 0, 121]),
        operation(11, "solve", values=[1, 0, -2]),
        operation(12, "reverse_dcf", target=1000, **dcf),
    ]
    good.append(operation(32, "arithmetic", expression="(42+6)*3/2"))
    good.append(operation(33, "arithmetic", expression="0.1+0.2"))
    good.append(operation(34, "arithmetic", expression="-1e2-(-2)*9+4/(-.5)"))
    bad = [
        request(13, "tools/call", name="os.system", arguments={}),
        operation(14, "stats", values=[1], path="C:/Windows"),
        operation(15, "series", values=["https://example.org"]),
        operation(16, "solve", values=["__import__('os')", 1]),
        operation(17, "solve", values=[1, 0, -(10**240)]),
        operation(18, "npv", values=[False, 1], rate=0.03),
        operation(19, "stats", values=[float("inf")]),
        operation(20, "stats", values=[1] * 513),
        operation(21, "series", values=[[1, 2], [3, 4]]),
        operation(22, "reverse_dcf", target=2000, **{**dcf, "wacc": 0.03}),
        operation(23, "dcf", growth=0.1, **{**dcf, "years": 500000000}),
        operation(24, "irr", values=[-10, 11, -1]),
        operation(25, "exec", code="open('test')"),
        operation(26, "reverse_dcf", target=123, **{**dcf, "years": 0}),
        operation(27, "series", values=[1, None]),
        operation(28, "stats", values=[1], axis=-1),
        operation(29, "reverse_dcf", target=-123, **dcf),
        operation(30, "reverse_dcf", target=1e25, **dcf),
    ]
    for idx, expr in enumerate(["", "(", "abc", "1/0", "__import__('os')", "1+1;print()", "123.4.5",
                                "10**10", "(2+2)*", "1 // 2", "1e999", "1e30*" * 5 + "2",
                                "()" * 129, "(" * 20 + "1" + ")" * 20, "1 + 2\n", ["1+2"]], start=35):
        bad.append(operation(idx, "arithmetic", expression=expr))
    data = [json.dumps(it) for it in good + bad] + ["x" * 66000, "{", json.dumps(request(31, "ping"))]
    process = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).with_name("python_compute.py"))],
        input="\n".join(data) + "\n", stdout=subprocess.PIPE, text=True, encoding="utf8",
        timeout=30, check=True,
    )
    lines = [json.loads(line) for line in process.stdout.splitlines()]
    replies = {row.get("id"): row.get("result") for row in lines}
    assert len(lines) == len(data) and replies[31] == {}
    assert all(it["error"]["code"] == -32700 for it in lines[-3:-1])
    assert replies[2]["tools"][0]["name"] == "python_compute"
    assert all(replies[it["id"]]["isError"] for it in bad)
    assert all(not replies[it["id"]].get("isError") for it in good)
    ok = {i: json.loads(replies[i]["content"][0]["text"]) for i in [*range(3, 13), 32, 33, 34]}
    assert ok[32]["result"] == 72 and ok[33]["decimal"] == "0.3" and ok[34]["result"] == -90
    assert ok[3]["sum"] == 6 and ok[3]["mean"] == 2
    assert ok[4]["roots"] == ["1", "2"] and ok[11]["roots"] == ["-sqrt(2)", "sqrt(2)"]
    assert ok[5]["delta"] == [None, 10, 11, -121, 4]
    assert ok[5]["growth_decimal"][-1] is None
    assert math.isclose(ok[5]["growth_decimal"][1], 0.10)
    assert math.isclose(ok[7]["enterprise_value"], 500 + 103 / 0.07)
    assert math.isclose(ok[8]["cagr"], 0.10)
    assert abs(ok[9]["npv"]) < 1e-10 and math.isclose(ok[10]["irr"], 0.10)
    # Verify root against a separate explicit year-by-year cashflow calculation.
    for i in [6, 12]:
        result = ok[i]
        growth = result["implied_growth"]
        stream = [100 * (1 + growth) ** t for t in range(1, 6)]
        stream[-1] += stream[-1] * 1.03 / 0.07
        price = sum(v / 1.10 ** year for year, v in enumerate(stream, start=1))
        assert abs(price - result["inputs"]["target"]) < 1e-8 and abs(result["residual"]) < 1e-8
    assert ok[12]["implied_growth"] < 0 < ok[6]["implied_growth"]
    return dict(passed=True, calculations=len(ok), rejected=len(bad), malformed=2, worker_alive=True,
                reverse_dcf=ok[6], engines=sorted({v["engine"] for v in ok.values()}))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
