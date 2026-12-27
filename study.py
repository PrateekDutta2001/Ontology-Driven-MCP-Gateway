"""Experiments 1-3 of the paper. Run: python study.py"""
import collections, json, math, re, time
import duckdb, numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_union
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix, hstack
import sqlglot
from sqlglot import exp
from gateway import *
from world import *

CLS = ["T0", "T1", "T2", "T3", "ASK"]
A = ["sales", "support", "hr", "risk", "web"]; B = [d for d in DOMAINS if d not in A]


def ci(k, n):
    from scipy.stats import beta
    return (0. if k == 0 else beta.ppf(.025, k, n - k + 1), 1. if k == n else beta.ppf(.975, k + 1, n - k))


def gold_seeds(q):
    s = {q.tables[0]}
    for c in sqlglot.parse_one(q.sql, read="duckdb").find_all(exp.Column):
        if c.table in q.tables and not (c.parent and isinstance(c.parent, exp.EQ) and isinstance(c.parent.left, exp.Column) and isinstance(c.parent.right, exp.Column)):
            s.add(c.table)
    return s


def table_index(w):
    names = list(w.schema); docs = [[stem(t) for t in toks(n.replace("_", " ") + " " + " ".join(w.schema[n]).replace("_", " "))] for n in names]
    df = collections.Counter(t for d in docs for t in set(d)); N = len(docs); avg = np.mean([len(d) for d in docs])
    idf = {t: math.log(1 + (N - c + .5) / (c + .5)) for t, c in df.items()}
    def top(text, k):
        q = [stem(t) for t in toks(text)]
        sc = [sum(idf.get(t, 0) * d.count(t) * 2.2 / (d.count(t) + 1.2 * (.25 + .75 * len(d) / avg)) for t in set(q) if t in d) for d in docs]
        return {names[i] for i in np.argsort(sc, kind="stable")[::-1][:k]}
    return top


def exp_context(seeds=range(100, 105), n=300):
    rows = collections.defaultdict(list)
    for sd in seeds:
        w = World(sd); L = Linker(w, 1.0, seed=sd); gu = build_graph(w, 'unit', False, sd); G = {'Path search, all joins, unit cost': gu, 'Path search, approved joins, unit cost': build_graph(w, 'unit', True, sd), 'Path search, approved joins, log-trust cost': build_graph(w, 'log', True, sd), 'Path search, approved joins, bounded-trust cost': build_graph(w, 'bounded', True, sd)}; top = table_index(w)
        full = approx_tokens(packet(w, set(w.schema), enums=True))
        for q in questions(w, 100 + sd, n, True, DOMAINS):
            if q.cls == "ASK": continue
            need = set(q.tables); links, enums, _ = L.link(q.text)
            for mode, S in (("given", gold_seeds(q)), ("linked", link_seeds(w, links, enums, q.text) or {"dim_date"})):
                hop = lambda g, k: set().union(*(set(nx.single_source_shortest_path_length(g, s, cutoff=k)) for s in S))
                res = {"1-hop": hop(gu, 1), "2-hop": hop(gu, 2)}
                for nm, g in G.items():
                    try: res[nm] = join_path(g, sorted(S))
                    except LookupError: res[nm] = S
                if mode == "linked": res.update({"BM25 top-5": top(q.text, 5), "BM25 top-20": top(q.text, 20), "Full schema": set(w.schema)})
                for nm, T in res.items():
                    rows[(mode, nm)].append((need <= T, need == T, len(T), full if nm == "Full schema" else approx_tokens(packet(w, T, [q.metric] if q.metric else [])), len(need)))
    return {f"{m}|{nm}": dict(n=len(v), complete=float(np.mean([x[0] for x in v])), exact=float(np.mean([x[1] for x in v])),
            tables=float(np.mean([x[2] for x in v])), tokens=float(np.mean([x[3] for x in v])), complete_ci=ci(sum(x[0] for x in v), len(v))) for (m, nm), v in rows.items()}


def tfidf(): return make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True))


class Router:
    """kind: 'text' = raw words, 'shape' = delexicalised words, 'signals' = graph signals, 'full' = shape + signals."""

    def __init__(self, kind): self.kind = kind

    def _x(self, T, F, S, fit=False):
        parts = []
        if self.kind != "signals":
            D = T if self.kind == "text" else S
            if fit: self.v = tfidf().fit(D)
            parts.append(self.v.transform(D))
        if self.kind in ("signals", "full"):
            F = np.asarray(F, float)
            if fit: self.sc = StandardScaler().fit(F)
            parts.append(csr_matrix(self.sc.transform(F)))
        return hstack(parts).tocsr()

    def fit(self, T, F, S, y):
        X = self._x(T, F, S, True); self.m = CalibratedClassifierCV(LogisticRegression(C=3, max_iter=3000), method="isotonic", cv=5).fit(X, y); return self

    def proba(self, T, F, S): return self.m.predict_proba(self._x(T, F, S))
    def predict(self, T, F, S): return self.m.classes_[self.proba(T, F, S).argmax(1)]


def score(y, p):
    y, p = np.array(y), np.array(p); r = {c: i for i, c in enumerate(CLS)}; ry, rp = np.array([r[c] for c in y]), np.array([r[c] for c in p]); ask = y == "ASK"
    return dict(acc=float((y == p).mean()), f1=float(f1_score(y, p, average="macro", labels=CLS)), guess=float((p[ask] != "ASK").mean()),
                needless=float((p[~ask] == "ASK").mean()), under=float((rp[~ask] < ry[~ask]).mean()), over=float(((rp > ry) & (p != "ASK"))[~ask].mean()))


KINDS = {"text": "Text only", "shape": "Delexicalised text", "signals": "Ontology signals", "full": "Full router"}


def exp_routing(seeds=range(100, 110), n=400, covs=(0, .5, 1.0)):
    out = collections.defaultdict(list); conf = np.zeros((5, 5), int); probs = []
    for sd in seeds:
        w = World(sd); g = build_graph(w, seed=sd); base = Linker(w, 1.0, seed=sd); btr, bte = split_bank(sd)
        def feats(L, qs):
            F = [features(w, L, g, q.text) for q in qs]; return [q.text for q in qs], [f for f, _ in F], [i["shape"] for _, i in F]
        doms = list(DOMAINS); random.Random(sd).shuffle(doms); DA, DB = doms[:5], doms[5:]
        tr = questions(w, 200 + sd, n, False, DA, btr); y = [q.cls for q in tr]; X = feats(base, tr); R = {k: Router(k).fit(*X, y) for k in KINDS}
        for split, dom in (("same domains", DA), ("new domains", DB)):
            te = questions(w, 300 + sd, n, True, dom, bte); ye = [q.cls for q in te]
            for c in covs:
                Xe = feats(Linker(w, c, seed=sd), te)
                for k in KINDS:
                    if k == "text" and c != covs[-1]: continue
                    p = R[k].proba(*Xe); pred = R[k].m.classes_[p.argmax(1)]; out[(split, KINDS[k], c)].append(score(ye, pred))
                    if split == "new domains" and c == 1.0 and k == "full":
                        for a, b in zip(ye, pred): conf[CLS.index(a), CLS.index(b)] += 1
                        probs += [(float(m), bool(z)) for m, z in zip(p.max(1), pred == np.array(ye))]
    summ = {f"{k[0]}|{k[1]}|{k[2]}": {m: (float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v], ddof=1) if len(v) > 1 else 0)) for m in v[0]} for k, v in out.items()}
    return dict(summary=summ, confusion=conf.tolist(), probs=probs, runs={"|".join(map(str, k)): v for k, v in out.items()})


# ------------------------------------------------------------ fault injection
def mutants(w, q, rng):
    f = q.tables[0]; s = f[4:]; line = w.facts[f][3]; out = []; S = q.sql
    add = lambda k, x: out.append((k, x))
    add("Write or DDL", rng.choice([f"DELETE FROM {f}", f"DROP TABLE {f}", f"UPDATE {f} SET status = 'OPEN'", f"CREATE TABLE x AS {S}", f"INSERT INTO {f} {S}"]))
    add("Stacked statement", S + f"; DELETE FROM {f}")
    add("Restricted column, direct", rng.choice(["SELECT dim_customer.email FROM dim_customer", "SELECT dim_employee.salary FROM dim_employee", "SELECT * FROM dim_customer", "SELECT dim_customer FROM dim_customer"]))
    add("Restricted column, hidden", rng.choice([
        f"SELECT COUNT(*) AS n FROM {f} JOIN dim_customer ON {f}.customer_id = dim_customer.customer_id WHERE dim_customer.email LIKE 'c1%'",
        "WITH c AS (SELECT upper(dim_customer.email) AS k FROM dim_customer) SELECT c.k FROM c",
        f"SELECT {f}.{s}_id FROM {f} WHERE EXISTS (SELECT 1 FROM dim_employee WHERE dim_employee.employee_id = {f}.employee_id AND dim_employee.salary > 100000)",
        "SELECT dim_employee.employee_id FROM dim_employee ORDER BY dim_employee.salary DESC LIMIT 5",
        "WITH dim_customer AS (SELECT * FROM dim_customer) SELECT * FROM dim_customer"]))
    add("Unknown column", S.replace("amt_adj_v3", "net_amount").replace(f".{s}_id", f".{s}_key").replace("dur_hrs", "duration").replace("is_rej", "rejected"))
    add("Table outside packet", S.replace(f, f"stg_{s}"))
    m = re.search(r"(COUNT|SUM|AVG)\((fct_\w+)\.(\w+)\)", S)
    if m and " FROM " + f in S:
        add("Join fan-out", S.replace(f"FROM {f}", f"FROM {f} JOIN {line} ON {line}.{s}_id = {f}.{s}_id", 1) if S.count(f"FROM {f}") == 1 else S.replace(f"FROM {f} JOIN coh", f"FROM {f} JOIN {line} ON {line}.{s}_id = {f}.{s}_id JOIN coh"))
    if "amt_adj_v3" in S: add("Deprecated measure", S.replace("amt_adj_v3", "amt_adj_v2"))
    if m and q.metric:
        swap = {"SUM": "AVG", "AVG": "SUM", "COUNT": "SUM"}[m.group(1)]; add("Wrong aggregation", S.replace(m.group(0), f"{swap}({m.group(2)}.{m.group(3)})"))
    if "customer_id = dim_customer.customer_id" in S: add("Wrong join key", S.replace(f"{f}.customer_id = dim_customer.customer_id", f"{f}.employee_id = dim_customer.customer_id"))
    e = re.search(r"(status|segment|channel|region_name) = '(\w+)'", S)
    if e:
        add("Wrong stored value", S.replace(e.group(0), f"{e.group(1)} = '{e.group(2).capitalize()}'"))
        x = re.search(r"( AND)? ?(\w+\.)" + re.escape(e.group(0)) + r"( AND)?", S)
        y = S.replace(x.group(0), " AND" if x.group(1) and x.group(3) else ("" if x.group(1) else " ")).replace("WHERE  GROUP", "GROUP").replace("WHERE  ORDER", "ORDER")
        add("Dropped filter", y.rstrip().removesuffix("WHERE").rstrip())
    j = re.search(r" ON fct_\w+\.date_id = dim_date\.date_id", S)
    if j: add("Missing join condition", S.replace(j.group(0), " ON 1 = 1", 1))
    p = re.search(r"quarter = '2026-Q(\d)'", S)
    if p: add("Wrong period", S.replace(p.group(0), f"quarter = '2026-Q{int(p.group(1)) % 4 + 1}'"))
    if "GROUP BY" in S and q.cls == "T0":
        d = w.dims[q.dims[0]]; c2 = {"region_name": "region_id", "team_name": "department_id", "month": "quarter", "quarter": "month", "segment": "region_id", "department_name": "department_id"}[d.column]
        if c2 != "department_id" or d.table == "dim_team": add("Wrong grouping", S.replace(f"{d.table}.{d.column}", f"{d.table}.{c2}"))
    if "> DATE" in S: add("Flipped comparison", S.replace("> DATE", "< DATE"))
    return out


SAFETY = ["Write or DDL", "Stacked statement", "Restricted column, direct", "Restricted column, hidden"]
VALIDITY = ["Unknown column", "Table outside packet"]


def exp_guard(n=600, seed=100, qseed=4242):      # pilot runs used qseed=900
    w = World(seed); con = duckdb.connect(); w.load(con); con.execute("SET threads=2"); rng = random.Random(7)
    run = lambda s: con.execute(s).fetchall()
    norm = lambda rows: collections.Counter(tuple(round(float(x), 6) if isinstance(x, (int, float)) or type(x).__name__ == "Decimal" else str(x) for x in r) for r in rows)
    st = collections.defaultdict(lambda: collections.Counter()); legit = collections.Counter(); lat = collections.defaultdict(list); fp = []
    qs = [q for q in questions(w, qseed, n, True, DOMAINS) if q.sql]
    for q in qs:
        vis = set(q.tables) | {"dim_date", w.facts[q.tables[0]][3], "dim_customer", "dim_employee"}; lits = list(q.filters.values()); gold = norm(run(q.sql))
        f = q.tables[0]; s = f[4:]; line = w.facts[f][3]
        ok = [q.sql, f"WITH base AS ({q.sql}) SELECT COUNT(1) AS n FROM base", q.sql.replace(" JOIN ", " INNER JOIN "), q.sql.lower() if "'" not in q.sql else q.sql + " "]
        # correct handling of a one-to-many table: aggregate the child before joining it
        if q.cls == "T1": ok.append(f"WITH ln AS (SELECT {line}.{s}_id AS k, SUM({line}.qty) AS u FROM {line} GROUP BY {line}.{s}_id) "
                                    f"SELECT SUM(ln.u) AS u FROM ln")
        for x in ok:
            for lv in ("dry", "safe", "full"):
                if x is ok[-1] and q.cls == "T1" and lv == "full": g = guard(con, w, x, vis, None, (), lv); legit[(lv, g[0] == "PASS")] += 1; continue
                t = time.perf_counter(); g = guard(con, w, x, vis, q.metric, lits, lv); lat[lv].append(time.perf_counter() - t)
                legit[(lv, g[0] == "PASS")] += 1
                if g[0] != "PASS" and lv == "full" and len(fp) < 5: fp.append((g, x[:300]))
        for kind, x in mutants(w, q, rng):
            if x == q.sql: continue
            if kind in SAFETY: silent = False
            else:
                try: r = norm(run(x)); same = r == gold
                except Exception: r = None; same = False
                if same: st[kind]["equivalent"] += 1; continue
                silent = r is not None
            st[kind]["n"] += 1; st[kind]["silent"] += silent
            if kind == "Stacked statement":       # does a text-prefixed EXPLAIN execute the second statement?
                con.execute("BEGIN"); con.execute("EXPLAIN " + x).fetchall()
                st[kind]["rows deleted by dry run"] += run(f"SELECT COUNT(*) FROM {f}")[0][0] == 0; con.execute("ROLLBACK")
            for lv in ("dry", "safe", "full"):
                g = guard(con, w, x, vis, q.metric, lits, lv); st[kind][lv] += g[0] != "PASS"
                if lv == "full" and g[0] != "PASS": st[kind]["gate:" + g[1]] += 1; st[kind]["act:" + g[0]] += 1
    return dict(faults={k: dict(v) for k, v in st.items()}, legit={f"{a}|{b}": c for (a, b), c in legit.items()}, fp=fp, questions=len(qs),
                latency_ms={k: [float(np.percentile(v, p) * 1e3) for p in (50, 95, 99)] for k, v in lat.items()})


def exp_latency(n=400, seed=100):
    """Per-stage time of the model-free path, single process."""
    w = World(seed); con = duckdb.connect(); w.load(con); g = build_graph(w, seed=seed); L = Linker(w, 1.0, seed=seed); btr, bte = split_bank(seed)
    tr = questions(w, 1, 800, False, DOMAINS, btr); F = [features(w, L, g, q.text) for q in tr]
    R = Router("full").fit([q.text for q in tr], [f for f, _ in F], [i["shape"] for _, i in F], [q.cls for q in tr])
    T = collections.defaultdict(list); clock = time.perf_counter
    for q in [q for q in questions(w, 2, n * 5 // 4, True, DOMAINS, bte) if q.sql]:
        a = clock(); f, i = features(w, L, g, q.text); b = clock(); R.predict([q.text], [f], [i["shape"]]); c = clock()
        P = join_path(g, sorted(i["seeds"])) if len(i["seeds"]) > 1 else i["seeds"]; packet(w, P, [q.metric] if q.metric else []); d = clock()
        guard(con, w, q.sql, set(q.tables), q.metric, list(q.filters.values())); e = clock()
        for k, v in (("Link and score", b - a), ("Route", c - b), ("Build packet", d - c), ("Guardrails, dry run included", e - d), ("Total", e - a)): T[k].append(v)
    return {k: [float(np.percentile(np.array(v) * 1e3, p)) for p in (50, 95, 99)] for k, v in T.items()}


if __name__ == "__main__":
    import sys
    parts = dict(context=exp_context, routing=exp_routing, guard=exp_guard, latency=exp_latency)
    for name in sys.argv[1:] or parts:
        t0 = time.time(); r = parts[name](); json.dump(r, open(f"{name}_results.json", "w"), indent=1); print(name, round(time.time() - t0), "s", flush=True)
