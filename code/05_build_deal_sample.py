"""deal sample 2014-2022 and sponsor classification"""

import glob, pandas as pd, numpy as np

# deals with sponsors
o = pd.read_csv("data/interim/deal_sponsors_resolved.csv", dtype=str)
o["y"] = o.ann_year.astype(int)
o["ann"] = pd.to_datetime(o.ann_date)
deals = pd.read_excel("data/raw/capitaliq/ciq_deals_2026-10-26.xlsx", header=4, dtype=str)

# consumer industries are industries in the deal list
CONS = set(deals.SPTR_IQ_TARGET_PRIMARY_INDUSTRY.dropna())

# earlier pe buyouts per buyer
h = pd.read_pickle("data/interim/ciq_pe_histories.pkl")
h["ann"] = pd.to_datetime(h.ann_date)
h["cons"] = h.target_ind.isin(CONS)
hl = h.assign(b=h.buyer_ids.str.split(";")).explode("b")
hl["b"] = hl.b.str.strip()
hl = hl[hl.b.notna() & (hl.b != "")]
byb = {k: g[["ann", "cons", "ciq_txn"]].sort_values("ann") for k, g in hl.groupby("b")}


# prior deals and prior consumer deals of a sponsor before a date
def prior(sid, date, txn):
    g = byb.get(sid)
    if g is None:
        return 0, 0
    g = g[(g.ann < date) & (g.ciq_txn != txn)]
    return len(g), int(g.cons.sum())


# orbis revenue by year
f = pd.read_pickle("data/interim/orbis_target_financials.pkl")
rev = {
    int(c.split()[-1]): c
    for c in f.columns
    if str(c).startswith("Operating revenue (Turnover) EUR")
}
for c in rev.values():
    f[c] = pd.to_numeric(f[c], errors="coerce")
f = f.drop_duplicates("BvD ID number").set_index("BvD ID number")
cw = pd.read_csv("data/interim/orbis_target_crosswalk_2026-11-09.csv", dtype=str)
t2b = dict(zip(cw.ciq_target_id, cw.bvd_id))


# usable means that revenue is in at least two years before and two after the deal
def cov(r):
    b = t2b.get(r.target_id)
    if not isinstance(b, str):
        return "no_orbis_match", None, 0, 0
    if b not in f.index:
        return "no_financials_row", b, 0, 0
    row = f.loc[b]
    pre = sum(pd.notna(row[rev[y]]) for y in rev if y < r.y)
    post = sum(pd.notna(row[rev[y]]) for y in rev if y > r.y)
    if pre + post == 0:
        return "no_revenue", b, 0, 0
    return ("usable" if pre >= 2 and post >= 2 else "too_few_years"), b, pre, post


s = o[o.y.between(2014, 2022)].copy()
s[["orbis_status", "bvd_id", "n_rev_pre", "n_rev_post"]] = s.apply(
    lambda r: pd.Series(cov(r)), axis=1
)

# stated focus in capital iq

u = pd.concat(
    [
        pd.read_excel(x, header=2, dtype=str).iloc[3:]
        for x in sorted(glob.glob("data/raw/capitaliq/sponsor_focus_chunks/*.xlsx"))
    ]
)
u = u[u["Entity ID"].notna()]
u["Entity ID"] = u["Entity ID"].str.replace(r"\.0$", "", regex=True)

# broad sectors
TOP = [
    "Financials",
    "Real Estate",
    "Energy and Utilities",
    "Materials",
    "Health Care",
    "Industrials",
    "Consumer",
    "Technology, Media & Telecommunications",
]


# stated consumer focus means consumer listed, at most two broad sectors
def stated(ioi):
    if not isinstance(ioi, str):
        return np.nan
    it = [x.strip() for x in ioi.split(";")]
    tops = [t for t in TOP if t in it]
    return float("Consumer" in it and len(tops) <= 2)


st = dict(zip(u["Entity ID"], u["Industries of Interest"].map(stated)))

# lead sponsor is the sponsor with the most prior deals. consumer share equals prior consumer deals / prior deals
rows = []
for _, r in s.iterrows():
    sp = [x for x in str(r.sponsor_ids_mgr).split(";") if x and x != "nan"]
    stats = [(x,) + prior(x, r.ann, r.ciq_txn_id) for x in sp]
    if stats:
        lead = max(stats, key=lambda t: t[1])
        shares = [c / n for _, n, c in stats if n >= 5]
        rows.append(
            dict(
                lead_sponsor_id=lead[0],
                lead_prior_deals=lead[1],
                lead_prior_consumer=lead[2],
                lead_consumer_share=lead[2] / lead[1] if lead[1] else np.nan,
                max_consumer_share_5plus=max(shares) if shares else np.nan,
                any_stated_consumer_focus=(
                    max([st.get(x, np.nan) for x in sp], default=np.nan)
                    if any(x in st for x in sp)
                    else np.nan
                ),
            )
        )
    else:
        rows.append({})
s = pd.concat([s.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

# in sample means usable and sponsor found. classifiable means lead has >= 5 prior deals
s["sponsor_resolved"] = s.n_sponsors.astype(int) > 0
s["in_sample"] = (s.orbis_status == "usable") & s.sponsor_resolved
s["classifiable"] = s.in_sample & (s.lead_prior_deals >= 5)
s.drop(columns=["ann", "y"]).to_csv("data/interim/deal_sample_2014_2022.csv", index=False)

# attrition
print("deals 2014-22", len(s))
print(s.orbis_status.value_counts().to_string())
print(
    "usable & sponsor resolved",
    s.in_sample.sum(),
    " usable but no PE sponsor (exits/unresolved)",
    ((s.orbis_status == "usable") & ~s.sponsor_resolved).sum(),
)
c = s[s.classifiable]
print("classifiable (lead >=5 prior deals)", len(c))
print(c.lead_consumer_share.describe().round(3).to_string())
for th in [0.2, 0.25, 0.3, 0.5]:
    print("share>=", th, (c.lead_consumer_share >= th).sum())
print(
    "q75",
    c.lead_consumer_share.quantile(0.75).round(3),
    " stated focus non-missing",
    c.any_stated_consumer_focus.notna().sum(),
    "stated specialist",
    (c.any_stated_consumer_focus == 1).sum(),
)
