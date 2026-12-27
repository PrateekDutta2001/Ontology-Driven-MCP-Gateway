"""Experiment 4: the MCP surface, exercised with a real client and scripted callers."""
import asyncio, json, random, time
import duckdb, numpy as np
from mcp import Client
from mcp_types import ElicitResult
from gateway import *
from world import *
from mcp_server import make_gateway, make_raw


async def run(n=300):
    w = World(100); con = duckdb.connect(); w.load(con); L = Linker(w, 1.0); rng = random.Random(31); dom = "support"
    T = lambda x: approx_tokens(x if isinstance(x, str) else json.dumps(x, separators=(",", ":"), default=str))
    out = dict(clear=0, clear_ok=0, amb=0, amb_ok=0, amb_one_round=0, silent=0, denied=0, denied_ok=0); lat = dict(clear=[], clarify=[]); tok = dict(gateway=[], clarify=[], raw=[]); calls = dict(raw=[])
    want = {}; rounds = []

    def body(res):
        x = res.structured_content if res.structured_content is not None else json.loads(res.content[0].text)
        return x["result"] if isinstance(x, dict) and set(x) == {"result"} else x

    async def elicit(ctx, params):
        rounds.append(params.requested_schema["properties"]["metric"]["enum"]); return ElicitResult(action="accept", content={"metric": want["m"]})

    srv, raw = make_gateway(w, L, con, dom), make_raw(w, con)
    async with Client(srv, elicitation_callback=elicit) as c, Client(raw) as r:
        tools = {k: [t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in (await x.list_tools()).tools] for k, x in (("gateway", c), ("raw", r))}
        out["protocol"] = str(c.protocol_version) if hasattr(c, "protocol_version") else None
        out["tool_tokens"] = {k: T(v) for k, v in tools.items()}; out["tools"] = {k: [t["name"] for t in v] for k, v in tools.items()}
        listing = body(await r.call_tool("list_tables", {}))
        qs = [q for q in questions(w, 7701, 5 * n, True, [dom], typo=0) if q.cls == "T0"][:n]
        for q in qs:
            gold = [[str(x) for x in row] for row in con.execute(q.sql).fetchmany(50)]
            want["m"] = q.metric; before = len(rounds); t = time.perf_counter(); a = body(await c.call_tool("ask_data", {"question": q.text})); lat["clear"].append(time.perf_counter() - t)
            out["clear"] += 1; out["needless"] = out.get("needless", 0) + (len(rounds) > before); out["clear_ok"] += sorted(a.get("rows", [])) == sorted(gold)
            if sorted(a.get("rows", [])) != sorted(gold) and len(out.setdefault("wrong_examples", [])) < 6: out["wrong_examples"].append([q.text, q.metric, q.dims, a.get("metric"), a.get("columns"), a["status"]])
            tok["gateway"].append(T(q.text) + T(a))
            d = [body(await r.call_tool("describe_table", {"table": x})) for x in q.tables]
            tok["raw"].append(T(listing) + sum(map(T, d)) + T(q.sql) + T(gold)); calls["raw"].append(2 + len(d))
        for k in range(n):
            f = rng.choice([f for f, v in w.facts.items() if v[0] == dom]); kind = rng.choice(["value", "cycle", "rej", "count"]); d = rng.choice(list(w.dims)); q = rng.choice(list(WINDOW))
            text = {"value": "show net value", "cycle": "turnaround", "rej": "rejection rate", "count": "volume"}[kind] + f" by {w.dims[d].names[0]} {WINDOW[q][k % 2]}"
            want["m"] = f"{f[4:]}.{kind}"; gold = [[str(x) for x in row] for row in con.execute(compile_metric(w, want["m"], [d], q)[0]).fetchmany(50)]
            before = len(rounds); t = time.perf_counter(); a = body(await c.call_tool("ask_data", {"question": text})); lat["clarify"].append(time.perf_counter() - t)
            out["amb"] += 1; out["amb_ok"] += sorted(a.get("rows", [])) == sorted(gold); out["amb_one_round"] += len(rounds) - before == 1; out["silent"] += len(rounds) == before
            if len(rounds) > before: tok["clarify"].append(2 * T(text) + T(rounds[-1]) + T(want["m"]) + T(a))
        # a caller asking for another domain's data never gets rows
        for q in [q for q in questions(w, 7801, 5 * 100, True, ["hr", "risk", "sales"], typo=0) if q.cls == "T0"][:100]:
            want["m"] = "call.value"; a = body(await c.call_tool("ask_data", {"question": q.text})); pass
            out["denied"] += 1; out["denied_ok"] += "rows" not in a
    P = lambda v: [float(np.percentile(np.array(v) * 1e3, p)) for p in (50, 95)]
    direct = []
    for q in qs:
        t = time.perf_counter(); lk = L.link(q.text); s, tb = compile_metric(w, q.metric, q.dims, q.filters.get("quarter"), q.filters.get("status")); guard(con, w, s, set(tb), q.metric, list(q.filters.values())); con.execute(s).fetchmany(50); direct.append(time.perf_counter() - t)
    out.update(latency_ms={**{k: P(v) for k, v in lat.items()}, "direct": P(direct)}, tokens={k: float(np.mean(v)) for k, v in tok.items()}, raw_calls=float(np.mean(calls["raw"])), listing_tokens=T(listing), options=float(np.mean([len(x) for x in rounds])))
    return out


if __name__ == "__main__":
    R = asyncio.run(run()); print(json.dumps(R, indent=1)); json.dump(R, open("mcp_results.json", "w"), indent=1)
