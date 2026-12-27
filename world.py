"""Synthetic enterprise warehouse, governed ontology and question generator.

Everything is seeded. No real company data and no language model is involved.
"""
import random
from collections import namedtuple

DOMAINS = {
    "sales": [("order", "orders"), ("quote", "quotes"), ("subscription", "subscriptions")],
    "finance": [("invoice", "invoices"), ("payment", "payments"), ("refund", "refunds")],
    "marketing": [("lead", "leads"), ("campaign send", "campaign sends"), ("coupon", "coupons")],
    "support": [("ticket", "tickets"), ("call", "calls"), ("chat", "chats")],
    "logistics": [("shipment", "shipments"), ("delivery", "deliveries"), ("stock transfer", "stock transfers")],
    "hr": [("job application", "job applications"), ("leave request", "leave requests"), ("timesheet", "timesheets")],
    "product": [("app session", "app sessions"), ("feature request", "feature requests"), ("bug report", "bug reports")],
    "risk": [("claim", "claims"), ("fraud alert", "fraud alerts"), ("audit", "audits")],
    "procurement": [("purchase order", "purchase orders"), ("supplier bid", "supplier bids"), ("contract", "contracts")],
    "web": [("page visit", "page visits"), ("cart", "carts"), ("signup", "signups")],
}
STATUS = ["OPEN", "COMPLETED", "REJECTED", "ON_HOLD"]
STATUS_WORDS = {"OPEN": ["open", "still open"], "COMPLETED": ["completed", "finished"],
                "REJECTED": ["rejected", "declined"], "ON_HOLD": ["on hold", "paused"]}
REGIONS = ["AMER", "APAC", "EMEA", "LATAM"]
SEGMENTS = ["ENTERPRISE", "SMB", "CONSUMER"]
CHANNELS = ["ONLINE", "PARTNER", "DIRECT"]

Edge = namedtuple("Edge", "child parent key pkey")          # child.key -> parent.pkey, many to one
Metric = namedtuple("Metric", "id fact formula names")
Dim = namedtuple("Dim", "id table column path names")       # path: approved tables after the fact


def slug(s):
    return s.replace(" ", "_")


class World:
    def __init__(self, seed=0, n_tables=300):
        r = self.rng = random.Random(seed)
        self.schema, self.edges, self.metrics, self.enums = {}, [], {}, {}
        self.deprecated, self.denied, self.facts, self.hubs = set(), set(), {}, set()
        t = self.schema
        t["dim_date"] = {"date_id": "INTEGER", "day": "DATE", "month": "VARCHAR", "quarter": "VARCHAR"}
        t["dim_region"] = {"region_id": "INTEGER", "region_name": "VARCHAR"}
        t["dim_customer"] = {"customer_id": "INTEGER", "segment": "VARCHAR", "region_id": "INTEGER",
                             "email": "VARCHAR", "created_on": "DATE"}
        t["dim_department"] = {"department_id": "INTEGER", "department_name": "VARCHAR"}
        t["dim_team"] = {"team_id": "INTEGER", "team_name": "VARCHAR", "department_id": "INTEGER"}
        t["dim_employee"] = {"employee_id": "INTEGER", "team_id": "INTEGER", "region_id": "INTEGER",
                             "salary": "INTEGER", "hired_on": "DATE"}
        t["dim_category"] = {"category_id": "INTEGER", "category_name": "VARCHAR"}
        t["dim_item"] = {"item_id": "INTEGER", "category_id": "INTEGER", "item_name": "VARCHAR"}
        self.denied |= {("dim_customer", "email"), ("dim_employee", "salary")}
        self.hubs |= {"dim_date", "dim_customer", "dim_employee", "dim_item"}
        E = self.edges
        E += [Edge("dim_customer", "dim_region", "region_id", "region_id"),
              Edge("dim_employee", "dim_region", "region_id", "region_id"),
              Edge("dim_employee", "dim_team", "team_id", "team_id"),
              Edge("dim_team", "dim_department", "department_id", "department_id"),
              Edge("dim_item", "dim_category", "category_id", "category_id")]
        self.enums.update({("dim_region", "region_name"): REGIONS, ("dim_customer", "segment"): SEGMENTS})
        for dom, ents in DOMAINS.items():
            for one, many in ents:
                s = slug(one)
                f, d, c = f"fct_{s}", f"fct_{s}_line", f"dim_{s}_source"
                t[c] = {f"{s}_source_id": "INTEGER", "channel": "VARCHAR", "owner_name": "VARCHAR"}
                t[f] = {f"{s}_id": "INTEGER", "date_id": "INTEGER", "event_date": "DATE", "customer_id": "INTEGER",
                        "employee_id": "INTEGER", f"{s}_source_id": "INTEGER", "status": "VARCHAR",
                        "amt_adj_v2": "INTEGER", "amt_adj_v3": "INTEGER", "dur_hrs": "INTEGER", "is_rej": "INTEGER"}
                t[d] = {f"{s}_line_id": "INTEGER", f"{s}_id": "INTEGER", "item_id": "INTEGER", "qty": "INTEGER"}
                self.facts[f] = (dom, one, many, d, c)
                self.deprecated.add((f, "amt_adj_v2"))
                self.enums[(f, "status")] = STATUS
                self.enums[(c, "channel")] = CHANNELS
                E += [Edge(f, "dim_date", "date_id", "date_id"), Edge(f, "dim_customer", "customer_id", "customer_id"),
                      Edge(f, "dim_employee", "employee_id", "employee_id"),
                      Edge(f, c, f"{s}_source_id", f"{s}_source_id"),
                      Edge(d, f, f"{s}_id", f"{s}_id"), Edge(d, "dim_item", "item_id", "item_id")]
                M = [("count", f"COUNT({f}.{s}_id)", [f"{one} count", f"number of {many}", f"{one} volume"]),
                     ("value", f"SUM({f}.amt_adj_v3)", [f"net {one} value", f"value of {many}", f"{one} revenue"]),
                     ("cycle", f"AVG({f}.dur_hrs)", [f"average {one} cycle time", f"{one} turnaround", f"time per {one}"]),
                     ("rej", f"AVG({f}.is_rej)", [f"{one} rejection rate", f"share of {many} rejected", f"{one} decline rate"])]
                for k, form, names in M:
                    self.metrics[f"{s}.{k}"] = Metric(f"{s}.{k}", f, form, names)
        # legacy, staging and look-alike tables fill the warehouse up to n_tables
        kinds = ["stg", "tmp", "bak", "legacy", "raw", "agg"]
        bases = [slug(o) for e in DOMAINS.values() for o, _ in e]
        i = 0
        while len(t) < n_tables:
            b, k = bases[i % len(bases)], kinds[(i // len(bases)) % len(kinds)]
            name = f"{k}_{b}" + ("" if f"{k}_{b}" not in t else f"_{i}")
            t[name] = {f"{b}_id": "INTEGER", "customer_id": "INTEGER", "region_id": "INTEGER", "status": "VARCHAR",
                       "amt_adj_v1": "INTEGER", "load_ts": "DATE", "src_flag": "VARCHAR"}
            # unapproved shortcut joins that a naive path search can fall into
            E += [Edge(name, f"fct_{b}", f"{b}_id", f"{b}_id"), Edge(name, "dim_region", "region_id", "region_id"),
                  Edge(name, "dim_customer", "customer_id", "customer_id")]
            i += 1
        self.dims = {
            "region": Dim("region", "dim_region", "region_name", ["dim_customer", "dim_region"],
                          ["region", "customer region", "geography"]),
            "segment": Dim("segment", "dim_customer", "segment", ["dim_customer"],
                           ["customer segment", "segment", "customer type"]),
            "team": Dim("team", "dim_team", "team_name", ["dim_employee", "dim_team"],
                        ["team", "employee team", "squad"]),
            "department": Dim("department", "dim_department", "department_name",
                              ["dim_employee", "dim_team", "dim_department"], ["department", "business unit", "org unit"]),
            "month": Dim("month", "dim_date", "month", ["dim_date"], ["month", "calendar month"]),
            "quarter": Dim("quarter", "dim_date", "quarter", ["dim_date"], ["quarter", "calendar quarter"]),
        }
        self.approved = {(e.child, e.parent) for e in E if not e.child.split("_")[0] in kinds}
        # join trust from a simulated query log: approved joins are common, unapproved ones rare but present
        self.trust, self.uses = {}, {}
        for e in E:
            ok = (e.child, e.parent) in self.approved
            n = r.randint(0, 3) if (not ok or r.random() < .10) else r.randint(20, 400)
            if (e.child, e.parent) == ("dim_employee", "dim_region"):
                n = r.randint(3, 12)
            self.uses[(e.child, e.parent)] = n
            self.trust[(e.child, e.parent)] = (n + 1) / (n + 6)

    # ---------- data
    def load(self, con, rows=400):
        r = random.Random(1)
        quarters = ["2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
        for name, cols in self.schema.items():
            con.execute(f"create table {name}(" + ",".join(f"{c} {t}" for c, t in cols.items()) + ")")
        days = [(i, f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}") for i in range(336)]
        ins = lambda t, v: con.execute(f"insert into {t} values " + ",".join(map(repr, v)))
        ins("dim_date", [(i, d, d[:7], quarters[(int(d[5:7]) - 1) // 3]) for i, d in days])
        ins("dim_region", list(enumerate(REGIONS)))
        ins("dim_customer", [(i, r.choice(SEGMENTS), r.randrange(4), f"c{i}@example.com", days[r.randrange(336)][1]) for i in range(80)])
        ins("dim_department", [(i, f"Dept {i}") for i in range(4)])
        ins("dim_team", [(i, f"Team {i}", i % 4) for i in range(10)])
        ins("dim_employee", [(i, r.randrange(10), r.randrange(4), r.randint(30, 200) * 1000, days[r.randrange(336)][1]) for i in range(40)])
        ins("dim_category", [(i, f"Category {i}") for i in range(6)])
        ins("dim_item", [(i, r.randrange(6), f"Item {i}") for i in range(30)])
        for f, (_, one, _, d, c) in self.facts.items():
            ins(c, [(i, CHANNELS[i % 3], f"Owner {i}") for i in range(9)])
            fr, lr, k = [], [], 0
            for i in range(rows):
                di = r.randrange(336); st = r.choice(STATUS); a = r.randint(100, 5000)
                fr.append((i, di, days[di][1], r.randrange(80), r.randrange(40), r.randrange(9), st, a + r.randint(5, 400), a, r.randint(1, 90), int(st == "REJECTED")))
                for _ in range(r.randint(1, 4)):
                    lr.append((k, i, r.randrange(30), r.randint(1, 9))); k += 1
            ins(f, fr); ins(d, lr)


# ---------------------------------------------------------------- questions
Q = namedtuple("Q", "text cls domain metric dims filters tables sql")
WINDOW = {"2026-Q1": ["in Q1 2026", "during the first quarter of 2026"], "2026-Q2": ["in Q2 2026", "during the second quarter of 2026"],
          "2026-Q3": ["in Q3 2026", "during the third quarter of 2026"], "2026-Q4": ["in Q4 2026", "during the fourth quarter of 2026"]}
# (template, SQL variant); every class has ten phrasings, split at random into training and held-out sets
BANK = {
 "T0": [("show {m} by {d} {w}", 0), ("what was {m} per {d} {w}", 0), ("{m} {w}", 2), ("{m} split by {d} for {s} {many} {w}", 3), ("give me {m} broken down by {d} {w}", 0),
        ("i need {m} for each {d} {w}", 0), ("could you pull {m} {w}", 2), ("report {m} of {s} {many} across {d} {w}", 3), ("{w} what did {m} look like by {d}", 0), ("tell me {m} {w} please", 2)],
 "T1": [("list the 10 largest {many} {w}", 0), ("what is the maximum amount of a single {one} {w}", 1), ("show the most recent {many} with status {s}", 2), ("which ten {many} were biggest {w}", 0),
        ("find the highest amount on any one {one} {w}", 1), ("pull up the latest {s} {many}", 2), ("ten biggest {many} by amount {w}", 0), ("how large was the largest {one} {w}", 1), ("give me the newest {many} that are {s}", 2), ("top 10 {many} by amount {w}", 0)],
 "T2": [("how many {many} came from {seg} customers in {reg} {w}", 0), ("list {many} handled by employees hired after June 2026 {w}", 1), ("total amount of {many} from {ch} sources for {seg} customers {w}", 2),
        ("count {many} placed by {seg} accounts located in {reg} {w}", 0), ("which {many} were worked on by staff who joined after June 2026 {w}", 1), ("sum the amount on {many} where the source is {ch} and the customer is {seg} {w}", 2),
        ("{many} from {reg} with a {seg} customer {w}, how many were there", 0), ("show {many} whose assigned employee started after June 2026 {w}", 1), ("what did {seg} customers bring in through {ch} {many} {w}", 2), ("number of {reg} {many} that belong to {seg} customers {w}", 0)],
 "T3": [("running total of {m} by month {w}", 0), ("{m} from customers whose first {one} was {w}", 1), ("month over month growth in {m}", 2), ("rank teams by {m} within each department {w}", 3),
        ("cumulative {m} month by month {w}", 0), ("{m} for the cohort that started with a first {one} {w}", 1), ("how did {m} change versus the previous month", 2), ("order the teams inside every department by {m} {w}", 3),
        ("{m} accumulated over the months {w}", 0), ("difference in {m} from one month to the next", 2)],
 "ASK": [("show net value by {d} {w}", 0), ("what was revenue {w}", 0), ("turnaround by {d} {w}", 0), ("active customers by {d} {w}", 0), ("{one} health score by {d} {w}", 0), ("give me the rejection rate per {d} {w}", 0),
         ("i need the volume {w}", 0), ("{one} quality index per {d} {w}", 0), ("pull {one} profitability {w}", 0), ("how many active customers {w}", 0)],
}


def split_bank(seed, k=7):
    r = random.Random(1000 + seed); tr, te = {}, {}
    for c, b in BANK.items():
        x = list(b); r.shuffle(x); tr[c], te[c] = x[:k], x[k:]
    return tr, te


def _typo(rng, text, p):
    out = []
    for w in text.split():
        if len(w) > 5 and w.isalpha() and rng.random() < p:
            i = rng.randrange(1, len(w) - 2); w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return " ".join(out)


def compile_metric(w, mid, dims=(), quarter=None, status=None):
    """The T0 path: a governed metric compiled to SQL without a model."""
    m = w.metrics[mid]; f = m.fact; tabs = [f]
    for d in dims:
        for t in w.dims[d].path:
            if t not in tabs: tabs.append(t)
    if quarter and "dim_date" not in tabs: tabs.append("dim_date")
    js = joins(w, tabs)
    sel = [f"{w.dims[d].table}.{w.dims[d].column}" for d in dims]
    wh = ([f"dim_date.quarter = '{quarter}'"] if quarter else []) + ([f"{f}.status = '{status}'"] if status else [])
    return (f"SELECT {', '.join(sel + [m.formula + ' AS metric_value'])} FROM {f}{js}" + (" WHERE " + " AND ".join(wh) if wh else "")
            + (f" GROUP BY {', '.join(sel)}" if sel else "")), tabs


def joins(w, tabs):
    out, seen = "", {tabs[0]}
    todo = list(tabs[1:])
    while todo:
        for t in todo:
            e = next((e for e in w.edges if (e.child in seen and e.parent == t) or (e.parent in seen and e.child == t)), None)
            if e:
                out += f" JOIN {t} ON {e.child}.{e.key} = {e.parent}.{e.pkey}"; seen.add(t); todo.remove(t); break
        else:
            raise ValueError(tabs)
    return out


def questions(w, seed, n, held_out, domains, bank=None, typo=.04):
    rng = random.Random(seed); out = []; bank = bank or BANK
    pool = [(f, v) for f, v in w.facts.items() if v[0] in domains]
    for k in range(n):
        cls = ["T0", "T1", "T2", "T3", "ASK"][k % 5]
        f, (dom, one, many, line, src) = rng.choice(pool); s = slug(one)
        mid = f"{s}.{rng.choice(['count', 'value', 'cycle', 'rej'])}"; m = w.metrics[mid]
        # training questions use the first two names of a metric, held-out ones the third
        name = m.names[2] if held_out else rng.choice(m.names[:2])
        d = rng.choice(list(w.dims)); dn = w.dims[d].names[-1] if held_out else w.dims[d].names[0]
        q = rng.choice(list(WINDOW)); win = rng.choice(WINDOW[q])
        st = rng.choice(STATUS); sw = STATUS_WORDS[st][0]
        seg, reg, ch = rng.choice(SEGMENTS), rng.choice(REGIONS), rng.choice(CHANNELS)
        tpl, i = rng.choice(bank[cls])
        text = tpl.format(m=name, d=dn, w=win, s=sw, one=one, many=many, seg=seg.lower() if seg != "SMB" else "SMB", reg=reg, ch=ch.lower())
        sql, tabs, dims, filt, mm = None, [f], [], {}, None
        J = lambda ts: joins(w, ts)
        if cls == "T0":
            dims = [] if i == 2 else [d]; stt = st if i == 3 else None; mm = mid
            sql, tabs = compile_metric(w, mid, dims, q, stt); filt = {"quarter": q, **({"status": st} if stt else {})}
        elif cls == "T1":
            if i == 2:
                sql = f"SELECT {f}.{s}_id, {f}.event_date FROM {f} WHERE {f}.status = '{st}' ORDER BY {f}.event_date DESC, {f}.{s}_id LIMIT 10"; filt = {"status": st}
            else:
                tabs = [f, "dim_date"]; filt = {"quarter": q}
                sql = (f"SELECT {f}.{s}_id, {f}.amt_adj_v3 FROM {f}{J(tabs)} WHERE dim_date.quarter = '{q}' ORDER BY {f}.amt_adj_v3 DESC, {f}.{s}_id LIMIT 10" if i == 0
                       else f"SELECT MAX({f}.amt_adj_v3) AS v FROM {f}{J(tabs)} WHERE dim_date.quarter = '{q}'")
        elif cls == "T2":
            filt = {"quarter": q}
            if i == 0:
                tabs = [f, "dim_customer", "dim_region", "dim_date"]; filt.update(segment=seg, region_name=reg)
                sql = f"SELECT COUNT({f}.{s}_id) AS v FROM {f}{J(tabs)} WHERE dim_customer.segment = '{seg}' AND dim_region.region_name = '{reg}' AND dim_date.quarter = '{q}'"
            elif i == 1:
                tabs = [f, "dim_employee", "dim_date"]
                sql = f"SELECT {f}.{s}_id FROM {f}{J(tabs)} WHERE dim_employee.hired_on > DATE '2026-06-30' AND dim_date.quarter = '{q}' ORDER BY {f}.{s}_id"
            else:
                tabs = [f, src, "dim_customer", "dim_date"]; filt.update(channel=ch, segment=seg)
                sql = f"SELECT SUM({f}.amt_adj_v3) AS v FROM {f}{J(tabs)} WHERE {src}.channel = '{ch}' AND dim_customer.segment = '{seg}' AND dim_date.quarter = '{q}'"
        elif cls == "T3":
            mm = mid
            if i == 0:
                tabs = [f, "dim_date"]; filt = {"quarter": q}
                sql = f"WITH b AS (SELECT dim_date.month AS mth, {m.formula} AS v FROM {f}{J(tabs)} WHERE dim_date.quarter = '{q}' GROUP BY dim_date.month) SELECT b.mth, SUM(b.v) OVER (ORDER BY b.mth) AS running FROM b"
            elif i == 1:
                tabs = [f, "dim_date"]; filt = {"quarter": q}
                sql = (f"WITH firsts AS (SELECT {f}.customer_id AS cid, MIN({f}.date_id) AS fd FROM {f} GROUP BY {f}.customer_id), "
                       f"coh AS (SELECT firsts.cid FROM firsts JOIN dim_date ON firsts.fd = dim_date.date_id WHERE dim_date.quarter = '{q}') "
                       f"SELECT {m.formula} AS v FROM {f} JOIN coh ON {f}.customer_id = coh.cid")
            elif i == 2:
                tabs = [f, "dim_date"]
                sql = f"WITH b AS (SELECT dim_date.month AS mth, {m.formula} AS v FROM {f}{J(tabs)} GROUP BY dim_date.month) SELECT b.mth, b.v - LAG(b.v) OVER (ORDER BY b.mth) AS delta FROM b"
            else:
                tabs = [f, "dim_employee", "dim_team", "dim_department", "dim_date"]; filt = {"quarter": q}
                sql = (f"WITH b AS (SELECT dim_department.department_name AS dep, dim_team.team_name AS tm, {m.formula} AS v FROM {f}{J(tabs)} WHERE dim_date.quarter = '{q}' "
                       f"GROUP BY dim_department.department_name, dim_team.team_name) SELECT b.dep, b.tm, RANK() OVER (PARTITION BY b.dep ORDER BY b.v DESC) AS rk FROM b")
        out.append(Q(_typo(rng, text, typo), cls, dom, mm, dims, filt, tabs if cls != "ASK" else [], sql))
    return out
