"""match each deal to up to 10 non-pe peers on industry, country, revenue and growth"""

import pandas as pd, numpy as np

# peers per deal
K = 10
s = pd.read_csv("data/interim/deal_sample_2014_2022.csv", dtype=str)
s = s[(s.orbis_status == "usable") & (s.sponsor_resolved == "True")].copy()
s["y"] = s.ann_year.astype(int)

# target revenue, country, industry
tp = pd.read_csv("data/interim/target_panel_long.csv", dtype={"bvd_id": str, "nace4": str})
trev = tp.pivot_table(index="bvd_id", columns="year", values="rev")
tinfo = tp.drop_duplicates("bvd_id").set_index("bvd_id")[["country", "nace4"]]

# candidates 1. main orbis download, calendar years
p1 = pd.read_pickle("data/interim/orbis_peers_stage1.pkl")
r1 = {
    int(c.split()[-1]): c
    for c in p1.columns
    if str(c).startswith("Operating revenue (Turnover) EUR")
}
U1 = pd.DataFrame(
    {y: pd.to_numeric(p1[c], errors="coerce").values for y, c in r1.items()},
    index=p1["BvD ID number"].values,
)
I1 = pd.DataFrame(
    {
        "country": p1["Country ISO code"].values,
        "nace4": p1["NACE Rev. 2, core code (4 digits)"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(4)
        .values,
        "src": "new",
    },
    index=U1.index,
)

# candidates 2. earlier download, relative years, last year assumed 2025
p2 = pd.read_csv("data/interim/orbis_peer_universe_wide.csv", dtype=str)
rel = {
    "Operating revenue (Turnover) EUR Last avail. yr": 0,
    **{f"Operating revenue (Turnover) EUR Year - {k}": k for k in range(1, 10)},
}
U2 = pd.DataFrame(
    {2025 - k: pd.to_numeric(p2[c], errors="coerce").values for c, k in rel.items()},
    index=p2["BvD ID number"].values,
)
I2 = pd.DataFrame(
    {
        "country": p2["Country ISO code"].values,
        "nace4": p2["NACE Rev. 2, core code (4 digits)"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(4)
        .values,
        "src": "old",
    },
    index=U2.index,
)

# pool of candidates, source 1 first
U = pd.concat([U1, U2[~U2.index.isin(U1.index)]])
I = pd.concat([I1, I2[~I2.index.isin(I1.index)]])

# drop pe targets
cw = pd.read_csv("data/interim/orbis_target_crosswalk_2026-11-09.csv", dtype=str)
pe = set(cw.bvd_id.dropna())
U = U[~U.index.isin(pe)]
I = I.loc[U.index]
I["nace3"] = I.nace4.str[:3]

# holding-company targets get the modal industry of their capital iq industry
deals = pd.read_excel("data/raw/capitaliq/ciq_deals_2026-10-26.xlsx", header=4, dtype=str)
ciqind = dict(zip(deals.SPTR_CIQ_TRANSACTION_ID, deals.SPTR_IQ_TARGET_PRIMARY_INDUSTRY))
s["ciq_ind"] = s.ciq_txn_id.map(ciqind)
s["nace4"] = s.bvd_id.map(tinfo.nace4)
HOLD = ("64", "66", "68", "70")
op = s[~s.nace4.fillna("00").str[:2].isin(HOLD)]
modal = op.groupby("ciq_ind").nace4.agg(lambda x: x.mode().iloc[0]).to_dict()
rows = []
how = []

# loop over deals
for _, r in s.iterrows():
    b = r.bvd_id
    y = r.y
    if b not in trev.index:
        how.append((r.ciq_txn_id, "no_target_rev", 0))
        continue
    tr = trev.loc[b]
    c, n4 = tinfo.loc[b, "country"], tinfo.loc[b, "nace4"]
    if str(n4)[:2] in HOLD and r.ciq_ind in modal:
        n4 = modal[r.ciq_ind]
    done = False
    # narrowest cell first
    for lvl, mask in [
        ("nace4_country", (I.nace4 == n4) & (I.country == c)),
        ("nace4_any", (I.nace4 == n4)),
        ("nace3_country", (I.nace3 == n4[:3]) & (I.country == c)),
    ]:
        pool = U[mask.values]
        # matching year = latest pre-deal year with target revenue and enough candidates
        for my in [y - 1, y - 2, y - 3, y]:
            t1 = tr.get(my)
            if not (t1 and t1 > 0) or my not in pool.columns:
                continue
            cand = pool[pool[my] > 0]
            if len(cand) >= K:
                done = True
                break
        if done:
            break
    if not done:
        how.append((r.ciq_txn_id, "none", 0))
        continue
    # distance = log revenue gap + growth gap
    d = np.abs(np.log(cand[my]) - np.log(t1))
    t0 = tr.get(my - 1)
    if t0 and t0 > 0 and (my - 1) in cand.columns:
        g = np.log(cand[my]) - np.log(cand[my - 1].where(cand[my - 1] > 0))
        d = d + np.abs(g - (np.log(t1) - np.log(t0))).fillna(1.0)
    # keep the closest
    pick = d.nsmallest(K)
    how.append((r.ciq_txn_id, lvl, len(pick)))
    for pid, dist in pick.items():
        rows.append(
            dict(
                ciq_txn_id=r.ciq_txn_id,
                target_bvd=b,
                peer_bvd=pid,
                level=lvl,
                match_year=my,
                deal_year=y,
                dist=dist,
                peer_src=I.loc[pid, "src"],
            )
        )

# save
m = pd.DataFrame(rows)
h = pd.DataFrame(how, columns=["ciq_txn_id", "level", "n"])
m.to_csv("data/interim/peer_matches_stage1.csv", index=False)
ids = sorted(set(m.peer_bvd))
open("data/interim/peer_bvd_ids_stage2.txt", "w").write("BvD ID number\n" + "\n".join(ids) + "\n")
print("deals matched", h[h.n > 0].shape[0], "of", len(s))
print(h.level.value_counts().to_dict())
print(
    "median dist",
    m.dist.median().round(3),
    " unique peers",
    len(ids),
    " from old universe",
    m.drop_duplicates("peer_bvd").peer_src.eq("old").sum(),
)
