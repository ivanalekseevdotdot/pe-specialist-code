"""sub-industry experience and non-branded flag for robustness"""

import pandas as pd, numpy as np

deals = pd.read_excel("data/raw/capitaliq/ciq_deals_2026-10-26.xlsx", header=4, dtype=str)
ind = dict(zip(deals.SPTR_CIQ_TRANSACTION_ID, deals.SPTR_IQ_TARGET_PRIMARY_INDUSTRY))
D = pd.read_csv("data/interim/deal_sample_2014_2022.csv", dtype=str).set_index("ciq_txn_id")
P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# one row per treated firm
t = (
    P[P.g > 0]
    .drop_duplicates("bvd_id")[["bvd_id", "ciq_txn_id", "classifiable", "lead_sponsor_id"]]
    .copy()
)
t["sub_industry"] = t.ciq_txn_id.map(ind)
h = pd.read_pickle("data/interim/ciq_pe_histories.pkl")
h["ann"] = pd.to_datetime(h.ann_date)
hl = h.assign(b=h.buyer_ids.str.split(";")).explode("b")
hl["b"] = hl.b.str.strip()
byb = {k: g for k, g in hl.groupby("b")}
out = []

# lead sponsor's prior deals, total and same sub-industry
for _, r in t.iterrows():
    n = same = np.nan
    if pd.notna(r.lead_sponsor_id):
        sid = str(int(float(r.lead_sponsor_id)))
        date = pd.to_datetime(D.loc[r.ciq_txn_id, "ann_date"])
        g = byb.get(sid, hl.iloc[0:0])
        g = g[(g.ann < date) & (g.ciq_txn != r.ciq_txn_id)]
        n = len(g)
        same = int((g.target_ind == r.sub_industry).sum())
    out.append(
        dict(
            bvd_id=r.bvd_id,
            sub_industry=r.sub_industry,
            prior_n=n,
            prior_same_sub=same,
            same_sub_share=same / n if n else np.nan,
            non_branded=r.sub_industry in ("Homebuilding", "Agricultural Products and Services"),
        )
    )
O = pd.DataFrame(out)
O.to_csv("data/interim/subindustry_flags.csv", index=False)
c = O[t.classifiable.astype(str).eq("True").values]
print(
    "classifiable",
    len(c),
    "| >=2 same-sub prior deals",
    (c.prior_same_sub >= 2).sum(),
    "| >=3",
    (c.prior_same_sub >= 3).sum(),
    "| non-branded targets",
    O.non_branded.sum(),
)
