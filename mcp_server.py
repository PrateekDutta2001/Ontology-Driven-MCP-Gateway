"""OntoGate as an MCP server (protocol revision 2026-07-28), plus a raw database server for comparison."""
import re
import uuid

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp_types import ElicitRequest, ElicitRequestFormParams, InputRequiredResult

from gateway import guard, stem, toks
from world import compile_metric

MAX_ROWS = 50


def make_gateway(w, linker, con, domain):
    """One server per authenticated role; `domain` is what that role may see."""
    srv = MCPServer("ontogate", instructions="Ask data questions in plain language. SQL is not accepted.")
    visible = {f: v for f, v in w.facts.items() if v[0] == domain}
    log = {}

    def answer(mid, question):
        links, enums, _ = linker.link(question)
        dims = [d for d, cov, _ in links["dim"] if cov > .95][:1]
        p = re.search(r"q([1-4]) 2026|(first|second|third|fourth) quarter of 2026", question.lower())
        n = int(p.group(1)) if p and p.group(1) else (["first", "second", "third", "fourth"].index(p.group(2)) + 1 if p else None)
        quarter = f"2026-Q{n}" if n else None
        status = next((v for v in enums if v in ("OPEN", "COMPLETED", "REJECTED", "ON_HOLD")), None)
        sql, tabs = compile_metric(w, mid, dims, quarter, status)
        verdict, gate, why = guard(con, w, sql, set(tabs), mid, [x for x in (quarter, status) if x])
        if verdict != "PASS": return {"status": "refused", "gate": gate}
        rows = con.execute(sql).fetchmany(MAX_ROWS); aid = uuid.uuid4().hex[:8]
        log[aid] = dict(sql=sql, metric=mid, formula=w.metrics[mid].formula, filters=dict(quarter=quarter, status=status))
        return {"status": "ok", "answer_id": aid, "metric": mid, "columns": dims + ["value"], "rows": [[str(x) for x in r] for r in rows]}

    def candidates(question):
        """Metrics the question could mean. All of them matched on the same words, so none is a better fit."""
        q = {linker.fix(stem(t)) for t in toks(question)}; best = {}
        for (kind, cid), doc in zip(linker.ids, linker.docs):
            if kind != "metric": continue
            hit = frozenset(t for t in doc if t in q); full = len(hit) == len(set(doc))
            key = (full, sum(linker.idf[t] for t in hit))
            if hit and (cid not in best or key > best[cid][0]): best[cid] = (key, hit)
        full = [c for c, (k, _) in best.items() if k[0]]
        if full:                                     # a fully named metric; keep the longest name only
            top = max(best[c][0][1] for c in full); full = [c for c in full if best[c][0][1] == top]
            return [c for c in full if w.metrics[c].fact in visible]
        named = {f for f, (_, one, many, _, _) in w.facts.items() if {stem(t) for t in toks(one)} <= q}
        if named and not named & set(visible): return []             # another role's data: same reply as an unknown term
        vis = {c: v for c, v in best.items() if w.metrics[c].fact in visible and w.metrics[c].id.split(".")[1] in kinds_of(v[1])}
        if not vis: return []
        words = lambda c: best[c][1] - {stem(t) for t in toks(w.facts[w.metrics[c].fact][1])}      # ignore the object name
        ref = max(vis, key=lambda c: (len(words(c)), vis[c][0])); return sorted(c for c in vis if words(c) == words(ref))

    def kinds_of(hit):
        return {m.id.split(".")[1] for m in w.metrics.values() for n in m.names if {stem(t) for t in toks(n)} & hit - {stem(t) for t in toks(w.facts[m.fact][1])} - {"of", "per", "number", "average", "net"}}

    @srv.tool(description="Answer a business question from governed data. May ask one clarifying question.")
    async def ask_data(question: str, ctx: Context) -> dict | InputRequiredResult:
        cands = candidates(question)
        reply = (ctx.input_responses or {}).get("metric")
        if reply is not None:                                   # second leg: the caller has chosen
            choice = (reply.content or {}).get("metric") if reply.action == "accept" else None
            return answer(choice, question) if choice in cands else {"status": "cancelled"}
        if len(cands) == 1: return answer(cands[0], question)
        if not cands: return {"status": "unmapped", "message": "No governed definition matches this question."}
        return InputRequiredResult(input_requests={"metric": ElicitRequest(params=ElicitRequestFormParams(
            message="Several governed definitions match. Which one do you mean?",
            requested_schema={"type": "object", "required": ["metric"], "properties": {"metric": {"type": "string", "enum": cands}}}))})

    @srv.tool(description="Look up the governed definition of a business term.")
    async def lookup_metric(term: str) -> dict:
        links, _, _ = linker.link(term)
        return {"matches": [dict(id=i, formula=w.metrics[i].formula) for i, c, _ in links["metric"][:3] if c > .5 and w.metrics[i].fact in visible]}

    @srv.tool(description="Return the SQL, formula and filters behind an earlier answer.")
    async def explain_answer(answer_id: str) -> dict:
        return log.get(answer_id, {"error": "unknown answer"})
    return srv


def make_raw(w, con):
    srv = MCPServer("raw-database")

    @srv.tool(description="List every table in the database.")
    async def list_tables() -> list[str]: return sorted(w.schema)

    @srv.tool(description="Describe the columns of one table.")
    async def describe_table(table: str) -> dict: return w.schema[table]

    @srv.tool(description="Run a SQL query and return the rows.")
    async def run_sql(sql: str) -> list: return [[str(x) for x in r] for r in con.execute(sql).fetchmany(MAX_ROWS)]
    return srv
