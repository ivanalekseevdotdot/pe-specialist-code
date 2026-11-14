"""find the pe sponsor behind each deal"""

import pandas as pd, re, glob, unicodedata

ROOT = "."


# clean company name. lowercase, no accents, no legal forms
def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    legal = r"\b(s ?a ?s|s ?a ?r ?l|s ?r ?l|s ?p ?a|s ?a|n ?v|b ?v|ab|as|a s|oy|oyj|gmbh|co|kg|ag|se|plc|ltd|limited|llc|inc|corp|corporation|holding|holdings|group|groupe|the|sl|slu|aps|spa|srl|sarl|sas|bv|nv|asa|sca|sicav|raif|lp|l p)\b"
    s = re.sub(legal, " ", s)
    return re.sub(r"\s+", " ", s).strip()


# split buyer ids
splitids = lambda s: [x.strip() for x in str(s).split(";") if x.strip() and x.strip() != "nan"]

# deal list
d = pd.read_excel(f"{ROOT}/data/raw/capitaliq/ciq_deals_2026-10-26.xlsx", header=4, dtype=str)
d = d[d.SPTR_TARGET_NAME.notna()].copy()
d["ann"] = pd.to_datetime(d.SPTR_ANN_DATE)

# all pe buyouts 1990-2026
h = pd.read_pickle("data/interim/ciq_pe_histories.pkl")
h["ann"] = pd.to_datetime(h.ann_date)
h["tn"] = h.target_name.map(norm)
h = h[h.tn != ""]

# capital iq investors
u = pd.concat(
    [
        pd.read_excel(f, header=2, dtype=str).iloc[3:]
        for f in sorted(glob.glob(f"{ROOT}/data/raw/capitaliq/sponsor_focus_chunks/*.xlsx"))
    ]
)
u = u[u["Entity ID"].notna()]
u["Entity ID"] = u["Entity ID"].str.replace(r"\.0$", "", regex=True)
investor = set(u["Entity ID"])
idname = dict(zip(u["Entity ID"], u["Entity Name"]))

# names for buyer ids
for ids, names in zip(d["391672"], d["324281"]):
    for i, n in zip(splitids(ids), [x.strip() for x in str(names).split(";")]):
        idname.setdefault(i, n)

# fund vehicle names
fundpat = re.compile(
    r"\b(fund|fonds|fondo|l\.?p\.?|sicav|fcpr|fcpi|fpci|sca|scsp|raif|partners [ivx]+|[ivx]+ (ab|lp|l p|scsp|ky|k s))\b",
    re.I,
)
hist_by_name = h.groupby("tn")

# investor-like names
pe_name = re.compile(
    r"(capital|partners|equity|invest|ventures|private|fund|fonds|gestion|sgeic|beteiligung|asset management|kapital)",
    re.I,
)
from collections import Counter

# pe deals per buyer
nbuy = Counter(i for ids in h.buyer_ids.dropna() for i in splitids(ids))
from rapidfuzz import process, fuzz

hist_names = list(hist_by_name.groups.keys())
_fz = {}


# closest name among earlier pe targets (score >= 92)
def fuzzy_key(n):
    if n in _fz:
        return _fz[n]
    m = (
        process.extractOne(n, hist_names, scorer=fuzz.token_sort_ratio, score_cutoff=92)
        if len(n) >= 5
        else None
    )
    _fz[n] = m[0] if m else None
    return _fz[n]


pe_by_activity = set()


def owners(name, date, depth=0):
    """pe buyers in the most recent pe deal of `name` before `date`"""
    n = norm(name)
    if n and n not in hist_by_name.groups:
        n = fuzzy_key(n) or ""
    if not n or depth > 2:
        return [], None
    g = hist_by_name.get_group(n)
    g = g[g.ann < date].sort_values("ann")
    if g.empty:
        return [], None
    r = g.iloc[-1]
    ids = splitids(r.buyer_ids)
    out = []
    for i in ids:
        if i in investor:
            out.append(i)
        else:
            sub, _ = owners(idname.get(i, ""), r.ann, depth + 1)
            if sub:
                out += sub
            elif nbuy.get(i, 0) >= 3:
                out.append(i)
                pe_by_activity.add(i)  # repeat pe buyer
    return out, r.ciq_txn


# sponsor per deal. direct investor, via platform, or investor by name
rows = []
for _, r in d.iterrows():
    buyers = splitids(r["391672"])
    names = [x.strip() for x in str(r["324281"]).split(";")]
    spons = []
    how = []
    via = []
    for i, n in zip(buyers, names + [""] * len(buyers)):
        if i in investor:
            spons.append(i)
            how.append("direct_investor")
        else:
            o, tx = owners(n, r.ann)
            o = [x for x in o if x in investor or x in pe_by_activity]
            if o:
                spons += o
                how.append("via_platform")
                via.append(f"{n} <- {tx}")
            elif pe_name.search(n) and nbuy.get(i, 0) >= 2:
                spons.append(i)
                how.append("investor_by_name")
            elif fundpat.search(n):
                how.append("fund_vehicle_unresolved")
            elif re.search(r"\([A-Z]+:[A-Z0-9.]+\)", n):
                how.append("listed_corporate")
            else:
                how.append("corporate_or_unresolved")
    spons = list(dict.fromkeys(spons))
    rows.append(
        dict(
            ciq_txn_id=r.SPTR_CIQ_TRANSACTION_ID,
            target_id=r.SPTR_TARGET_ID,
            target_name=r.SPTR_TARGET_NAME,
            ann_date=r.ann.date(),
            ann_year=r.ann.year,
            buyer_ids=";".join(buyers),
            buyer_names=r["324281"],
            sponsor_ids=";".join(spons),
            sponsor_names="; ".join(idname.get(s, s) for s in spons),
            n_sponsors=len(spons),
            resolution=";".join(how),
            platform_link=" | ".join(via),
        )
    )

# replace fund vehicles by their manager
uu = u.copy()
uu["n"] = uu["Entity Name"].map(norm)
uu["first"] = uu.n.str.split().str[0]
uu["isfund"] = uu["Company Type"].eq("Private Fund") | uu["Entity Name"].str.contains(fundpat)
mgr_pool = uu[~uu.isfund]


def manager(i):
    nm = idname.get(i, "")
    if not (i in set(uu.loc[uu.isfund, "Entity ID"]) or fundpat.search(nm)):
        return i
    t = norm(nm).split()
    if not t or len(t[0]) < 4:
        return i
    cand = mgr_pool[mgr_pool["first"] == t[0]]
    if cand.empty:
        return i
    cand = cand.assign(k=cand["Entity ID"].map(lambda x: nbuy.get(x, 0))).sort_values(
        "k", ascending=False
    )
    return cand["Entity ID"].iloc[0]


for r in rows:
    ids = [x for x in r["sponsor_ids"].split(";") if x]
    m = list(dict.fromkeys(manager(x) for x in ids))
    r["sponsor_ids_mgr"] = ";".join(m)
    r["sponsor_names_mgr"] = "; ".join(idname.get(x, x) for x in m)

# save
o = pd.DataFrame(rows)
o.to_csv(f"{ROOT}/data/interim/deal_sponsors_resolved.csv", index=False)
w = o[o.ann_year.between(2018, 2022)]
print("all deals", len(o), "resolved", (o.n_sponsors > 0).mean().round(3))
print(
    "2018-22",
    len(w),
    "resolved",
    (w.n_sponsors > 0).sum(),
    "via platform",
    w.resolution.str.contains("via_platform").sum(),
)
