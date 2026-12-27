"""OntoGate reference prototype: linking, routing features, context builder, guardrails."""
import math
import random
import re
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from world import STATUS, STATUS_WORDS

PERIOD = re.compile(r"\b(?:q[1-4]|(?:first|second|third|fourth) quarter of) 2026")
toks = lambda text: re.findall(r"[a-z0-9]+", text.lower())
stem = lambda t: t[:-3] + "y" if t.endswith("ies") and len(t) > 4 else (t[:-1] if t.endswith("s") and not t.endswith("ss") and len(t) > 3 else t)
approx_tokens = lambda text: math.ceil(len(text) / 4)          # four characters per token


def grams(term, n=3):
    s = f"#{term}#"
    return {s[i:i + n] for i in range(len(s) - n + 1)}


# ------------------------------------------------------------------ 1. linking
class Linker:
    """BM25 plus character n-gram similarity over concept names, fused by reciprocal rank."""

    def __init__(self, w, coverage=1.0, k1=1.2, b=.3, seed=0):
        """coverage: share of the reserved (third) names that the ontology already knows."""
        self.w, self.k1, self.b = w, k1, b
        rng = random.Random(seed); extra = lambda names: names[:2] + (names[2:3] if rng.random() < coverage else [])
        self.ids, docs = [], []
        for m in w.metrics.values():
            for nm in extra(m.names): self.ids.append(("metric", m.id)); docs.append(nm)
        for d in w.dims.values():
            for nm in extra(d.names): self.ids.append(("dim", d.id)); docs.append(nm)
        for f, (_, one, many, _, _) in w.facts.items():
            for nm in (one, many): self.ids.append(("entity", f)); docs.append(nm)
        for t, nms in {"dim_employee": ["employees", "employee hire date"], "dim_customer": ["customers"]}.items():
            for nm in nms: self.ids.append(("attr", t)); docs.append(nm)
        self.docs = [[stem(t) for t in toks(d)] for d in docs]
        self.gram = [set().union(*(grams(t) for t in d)) for d in self.docs]
        df = Counter(t for d in self.docs for t in set(d)); N = len(self.docs)
        self.idf = {t: math.log(1 + (N - c + .5) / (c + .5)) for t, c in df.items()}
        self.vocab = list(self.idf); self.vgram = {t: grams(t) for t in self.vocab}
        self.avg = np.mean([len(d) for d in self.docs])
        self.enum = {}
        for vals in w.enums.values():
            for v in vals: self.enum[v.lower().replace("_", " ")] = v
        for k, ws in STATUS_WORDS.items(): self.enum[ws[0]] = k

    def fix(self, t):
        """Map a misspelt token to the closest vocabulary token, if it is close enough."""
        if t in self.idf or len(t) < 5: return t
        g = grams(t); best, sc = t, .45
        for v in self.vocab:
            if abs(len(v) - len(t)) > 2 or sorted(v) != sorted(t) and len(g & self.vgram[v]) / len(g | self.vgram[v]) < .5: continue
            s = 1.0 if sorted(v) == sorted(t) else len(g & self.vgram[v]) / len(g | self.vgram[v])
            if s > sc: best, sc = v, s
        return best

    def link(self, text):
        text = PERIOD.sub(" ", text.lower())                       # a named period is a filter, not a grouping
        q = [self.fix(stem(t)) for t in toks(text)]; qs = set(q); qg = set().union(*(grams(t) for t in q)) if q else set()
        bm = np.zeros(len(self.docs)); ch = np.zeros(len(self.docs)); cov = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            hit = [t for t in d if t in qs]
            if hit:
                bm[i] = sum(self.idf[t] * (self.k1 + 1) / (1 + self.k1 * (1 - self.b + self.b * len(d) / self.avg)) for t in hit)
            ch[i] = len(self.gram[i] & qg) / len(self.gram[i])
            cov[i] = sum(self.idf[t] for t in hit) / sum(self.idf[t] for t in d)
        r1, r2 = np.empty(len(bm)), np.empty(len(bm))
        r1[np.argsort(-bm, kind="stable")] = np.arange(len(bm)); r2[np.argsort(-ch, kind="stable")] = np.arange(len(bm))
        fused = 1 / (60 + r1) + 1 / (60 + r2)
        out = defaultdict(dict)
        for i, (kind, cid) in enumerate(self.ids):
            s = (cov[i], fused[i])
            if cid not in out[kind] or s > out[kind][cid]: out[kind][cid] = s
        low = " " + " ".join(toks(text)) + " "
        enums = {v for k, v in self.enum.items() if f" {k} " in low}
        return {k: sorted(((c, s[0], s[1]) for c, s in v.items()), key=lambda x: (-x[1], -x[2])) for k, v in out.items()}, enums, q


# ------------------------------------------------------------------ 2. routing features
def delexicalise(w, linker, text):
    """Replace every span the ontology recognises by its type, so that domain vocabulary disappears from the text."""
    ws = [linker.fix(stem(t)) for t in toks(text)]
    if not hasattr(linker, "spans"):
        linker.spans = {}
        for (kind, _), d in zip(linker.ids, linker.docs): linker.spans.setdefault(tuple(d), {"metric": "METRIC", "dim": "DIM", "entity": "ENTITY", "attr": "ATTR"}[kind])
        for k in linker.enum: linker.spans.setdefault(tuple(stem(t) for t in toks(k)), "VALUE")
        for q in range(1, 5): linker.spans[(f"q{q}", "2026")] = "PERIOD"
        for o in ("first", "second", "third", "fourth"): linker.spans[(o, "quarter", "of", "2026")] = "PERIOD"
    out, i = [], 0
    while i < len(ws):
        for n in range(min(6, len(ws) - i), 0, -1):
            tag = linker.spans.get(tuple(ws[i:i + n]))
            if tag: out.append(tag); i += n; break
        else: out.append(ws[i]); i += 1
    return " ".join(out)


def features(w, linker, graph, text):
    links, enums, q = linker.link(text)
    m, d, e = links["metric"], links["dim"], links["entity"]
    top, second = m[0], next((x for x in m[1:] if x[0].split(".")[1] == m[0][0].split(".")[1]), m[1])
    vocab = set(linker.idf); stop = {"show", "by", "in", "the", "of", "what", "for", "me", "each", "per", "how", "many", "give", "i", "need"}
    content = [t for t in q if t not in stop]
    known = np.mean([t in vocab or t in linker.enum for t in content]) if content else 0
    seeds = link_seeds(w, links, enums, text)
    try: path = join_path(graph, sorted(seeds)) if seeds else set()
    except LookupError: path = set()
    ents = [x for x in e if x[1] > .95]
    shape = delexicalise(w, linker, text); tags = shape.split()
    f = [top[1], top[1] - second[1], d[0][1], d[0][1] - d[1][1], e[0][1], len(ents), known, len(path), len(enums), tags.count("METRIC"), tags.count("ENTITY"), tags.count("VALUE")]
    return f, dict(links=links, enums=enums, seeds=seeds, path=path, shape=shape)


def link_seeds(w, links, enums, text):
    """Tables named directly by the question, before any bridging table is added."""
    m, d, e = links["metric"], links["dim"], links["entity"]
    fact = w.metrics[m[0][0]].fact if m[0][1] > .95 else (e[0][0] if e[0][1] > .95 else (w.metrics[m[0][0]].fact if m[0][1] > .6 else None))
    seeds = {fact} if fact else set()
    seeds |= {w.dims[x[0]].table for x in d if x[1] > .95} | {x[0] for x in links["attr"] if x[1] > .95}
    for (t, c), vals in w.enums.items():
        if (t.startswith("dim_") and not t.endswith("_source") or fact and t == w.facts[fact][4]) and enums & set(vals): seeds.add(t)
    if re.search(r"q[1-4] 2026|quarter of 2026|month", text.lower()): seeds.add("dim_date")
    return seeds


FEATURES = ["metric coverage", "metric margin", "dimension coverage", "dimension margin", "entity coverage", "entities linked", "known-term share",
            "join-path size", "enum values linked", "metric spans", "entity spans", "value spans"]


# ------------------------------------------------------------------ 3. context builder
LAMBDA = 0.1          # holds for join trees of up to nine joins


def build_graph(w, cost="bounded", approved_only=True, seed=0):
    """cost: 'unit' = 1 per join; 'log' = -log(trust); 'bounded' = 1 + LAMBDA (1 - trust).
    A tree of h joins costs at most h (1 + LAMBDA), so with LAMBDA < 1/H trust breaks ties between trees of equal
    size but never buys an extra join, for every tree of up to H joins. Node order is shuffled to avoid lucky ties."""
    order = list(w.schema); random.Random(seed).shuffle(order)
    g = nx.Graph(); g.add_nodes_from(order); edges = list(w.edges); random.Random(seed + 1).shuffle(edges)
    for e in edges:
        k = (e.child, e.parent)
        if approved_only and k not in w.approved: continue
        c = {"unit": 1.0, "log": .05 - math.log(w.trust[k]), "bounded": 1 + LAMBDA * (1 - w.trust[k])}[cost]
        if not g.has_edge(*k) or c < g[e.child][e.parent]["w"]: g.add_edge(*k, w=c)
    return g


def join_path(graph, seeds):
    seeds = list(dict.fromkeys(seeds))
    if len(seeds) < 2: return set(seeds)
    reach = nx.node_connected_component(graph, seeds[0])
    if not set(seeds) <= reach: raise LookupError("no join path")
    return set(nx.algorithms.approximation.steiner_tree(graph.subgraph(reach), seeds, weight="w", method="mehlhorn").nodes)


def ddl(w, tables):
    return "\n".join(f"TABLE {t}(" + ", ".join(f"{c} {ty}" for c, ty in w.schema[t].items() if (t, c) not in w.denied) + ")" for t in sorted(tables))


def packet(w, tables, metrics=(), enums=True):
    """Text sent to a model: visible columns, approved joins, formulas, grain and allowed values."""
    out = [ddl(w, tables)]
    for e in w.edges:
        if e.child in tables and e.parent in tables and (e.child, e.parent) in w.approved:
            out.append(f"JOIN {e.child}.{e.key} = {e.parent}.{e.pkey} many-to-one")
    for t in tables:
        if t in w.facts: out.append(f"GRAIN {t}: one row per {w.facts[t][1]}; aggregate before joining {w.facts[t][3]}")
    for m in metrics: out.append(f"METRIC {m} = {w.metrics[m].formula}")
    if enums:
        for (t, c), v in w.enums.items():
            if t in tables: out.append(f"VALUES {t}.{c}: {', '.join(v)}")
    return "\n".join(out)


# ------------------------------------------------------------------ 4. guardrails
WRITES = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter, exp.TruncateTable, exp.Command, exp.Into)


class Reject(Exception):
    def __init__(self, gate, action, why): self.gate, self.action, self.why = gate, action, why


def _source(scope, col):
    while scope.parent and col.table not in scope.sources: scope = scope.parent
    return scope.sources.get(col.table)


def gate_shape(sql, dialect="duckdb"):
    try: st = sqlglot.parse(sql, read=dialect)
    except sqlglot.errors.SqlglotError: raise Reject("shape", "REPAIR", "syntax error")
    if len(st) != 1 or not isinstance(st[0], exp.Query): raise Reject("shape", "BLOCK", "one SELECT statement only")
    if any(st[0].find(x) for x in WRITES): raise Reject("shape", "BLOCK", "write or DDL")
    return st[0]


def gate_access(tree, w, visible, dialect="duckdb"):
    schema = {t: w.schema[t] for t in visible}
    for with_ in tree.find_all(exp.With):
        later = {c.alias_or_name.lower() for c in with_.expressions}
        for cte in with_.expressions:
            if any(t.name.lower() in later for t in cte.this.find_all(exp.Table)): raise Reject("access", "REPAIR", "CTE name hides a table")
            later.discard(cte.alias_or_name.lower())
    if any(isinstance(s, exp.Star) and not isinstance(s.parent, exp.Count) for s in tree.find_all(exp.Star)):
        raise Reject("access", "REPAIR", "name the columns")
    try:
        tree = qualify(tree, schema=schema, dialect=dialect, validate_qualify_columns=False)
        if tree.find(exp.TableColumn): raise Reject("access", "REPAIR", "whole-row reference")
        scopes = traverse_scope(tree)
        for s in scopes:
            for src in s.sources.values():
                if isinstance(src, exp.Table) and (src.db or src.name not in schema): raise Reject("access", "REPAIR", f"{src.name} not in packet")
        for s in scopes:
            for c in s.columns:
                src = _source(s, c)
                if isinstance(src, exp.Table):
                    if (src.name, c.name) in w.denied: raise Reject("access", "BLOCK", "restricted column")
                    if c.name not in schema[src.name]: raise Reject("access", "REPAIR", f"unknown column {c.name}")
                elif src is None: raise Reject("access", "REPAIR", f"cannot resolve {c.name}")
    except sqlglot.errors.SqlglotError: raise Reject("access", "REPAIR", "unknown or ambiguous column")
    return tree, scopes


def gate_meaning(tree, scopes, w, metric=None, literals=()):
    """Checks that need the ontology: approved joins, grain, formula, enum values, requested filters."""
    keys = {frozenset([(e.child, e.key), (e.parent, e.pkey)]) for e in w.edges if (e.child, e.parent) in w.approved}
    one_to_many = {(e.parent, e.child) for e in w.edges}
    seen_formula, lits = set(), set()
    for s in scopes:
        base = {a: x.name for a, x in s.sources.items() if isinstance(x, exp.Table)}
        phys = lambda c: (base.get(c.table), c.name)
        linked = nx.Graph(); linked.add_nodes_from(s.sources)
        for eq in (x for x in s.find_all(exp.EQ)):
            l, r = eq.left, eq.right
            if isinstance(l, exp.Column) and isinstance(r, exp.Column) and l.table != r.table:
                linked.add_edge(l.table, r.table)
                if l.table in base and r.table in base and frozenset([phys(l), phys(r)]) not in keys: raise Reject("meaning", "REPAIR", "join not approved")
        if len(s.selected_sources) > 1 and not nx.is_connected(linked.subgraph(s.selected_sources)): raise Reject("meaning", "REPAIR", "missing join condition")
        if any(phys(c) in w.deprecated for c in s.columns): raise Reject("meaning", "REPAIR", "deprecated measure")
        for agg in s.find_all(exp.AggFunc):
            if isinstance(agg, (exp.Max, exp.Min)) or agg.find_ancestor(exp.Window): continue
            if isinstance(agg.this, exp.Distinct): continue
            for c in agg.find_all(exp.Column):
                t = base.get(c.table)
                if t:
                    # any selected table reached through a one-to-many step repeats t's rows
                    frontier, reach = [t], {t}
                    while frontier:
                        x = frontier.pop()
                        for y in base.values():
                            if y in reach: continue
                            if (x, y) in one_to_many: raise Reject("meaning", "REPAIR", f"{y} repeats rows of {t}")
                            if (y, x) in one_to_many: reach.add(y); frontier.append(y)
            norm = agg.copy()
            for c in norm.find_all(exp.Column): c.set("table", exp.to_identifier(base.get(c.table, c.table)))
            seen_formula.add(norm.sql(normalize=True).replace('"', "").lower())
        for eq in s.find_all(exp.EQ, exp.In):
            col = eq.this if isinstance(eq.this, exp.Column) else None
            vals = [x for x in ([eq.expression] if isinstance(eq, exp.EQ) else eq.expressions) if isinstance(x, exp.Literal)]
            if col is not None and col.table in base:
                allowed = w.enums.get(phys(col))
                for v in vals:
                    lits.add(v.this)
                    if allowed and v.this not in allowed: raise Reject("meaning", "REPAIR", f"{v.this} is not a stored value")
    if metric and w.metrics[metric].formula.lower() not in seen_formula: raise Reject("meaning", "REPAIR", "formula differs from the governed one")
    if set(literals) - lits: raise Reject("meaning", "REPAIR", "a requested filter is missing")


def gate_cost(con, w, tree, sql, literals):
    """Every fact scan needs a date restriction when the question names a period."""
    if any(x.startswith("2026-Q") for x in literals) and not any(t.name == "dim_date" for t in tree.find_all(exp.Table)):
        raise Reject("cost", "REPAIR", "no period filter on a fact table")


def gate_dry_run(con, sql):
    """Runs inside a transaction that is always rolled back: EXPLAIN covers only the first statement of a batch."""
    con.execute("BEGIN")
    try: con.execute("EXPLAIN " + sql).fetchall()
    except Exception as e: raise Reject("dry run", "REPAIR", type(e).__name__)
    finally: con.execute("ROLLBACK")


def guard(con, w, sql, visible, metric=None, literals=(), level="full"):
    """level: 'dry' = dry run only, 'safe' = shape + access + dry run, 'full' = all gates."""
    try:
        if level != "dry":
            tree = gate_shape(sql); tree, scopes = gate_access(tree, w, visible)
            if level == "full":
                gate_meaning(tree, scopes, w, metric, literals); gate_cost(con, w, tree, sql, literals)
        gate_dry_run(con, sql)
        return ("PASS", None, None)
    except Reject as r:
        return (r.action, r.gate, r.why)
