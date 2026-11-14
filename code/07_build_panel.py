"""estimation panel of targets and matched peers"""

import pandas as pd, numpy as np

s = pd.read_csv("data/interim/deal_sample_2014_2022.csv", dtype=str)
s = s[s.in_sample == "True"].copy()
s["g"] = s.ann_year.astype(int)

# first deal per target
s = s.sort_values("g").drop_duplicates("bvd_id")
for c in ["lead_consumer_share", "lead_prior_deals", "any_stated_consumer_focus"]:
    s[c] = pd.to_numeric(s[c], errors="coerce")

# specialist means lead has >= 5 prior deals and >= 20% in consumer
s["classifiable"] = s.lead_prior_deals >= 5
s["specialist"] = np.where(s.classifiable, (s.lead_consumer_share >= 0.20).astype(float), np.nan)

# sponsor found through current orbis owner
s["via_guo"] = s.resolution.str.contains("via_orbis_guo", na=False)
tp = pd.read_csv("data/interim/target_panel_long.csv", dtype={"bvd_id": str, "nace4": str})
pp = pd.read_csv("data/interim/peer_panel_long.csv", dtype={"bvd_id": str, "nace4": str})
m = pd.read_csv("data/interim/peer_matches_stage1.csv", dtype=str)

# peers that are not pe targets
peers = set(m.peer_bvd) - set(s.bvd_id)

# treated and controls
T = tp[tp.bvd_id.isin(s.bvd_id)].merge(
    s[
        [
            "bvd_id",
            "g",
            "ciq_txn_id",
            "specialist",
            "classifiable",
            "lead_consumer_share",
            "any_stated_consumer_focus",
            "via_guo",
            "lead_sponsor_id",
        ]
    ],
    on="bvd_id",
)
C = pp[pp.bvd_id.isin(peers)].copy()
C["g"] = 0
P = pd.concat([T.assign(treated=1), C.assign(treated=0)], ignore_index=True)
P = P[P.year.between(2012, 2025)]

# covariates from the year before the (matched) deal
gpeer = m.assign(g=m.deal_year.astype(int)).groupby("peer_bvd").g.min()
P["gref"] = np.where(P.g > 0, P.g, P.bvd_id.map(gpeer))

# pre-deal ebitda margin, extreme values capped as in the estimation
lo = P.groupby("year").ebitda_m.transform(lambda x: x.quantile(0.01))
hi = P.groupby("year").ebitda_m.transform(lambda x: x.quantile(0.99))
P["ebitda_m_w"] = P.ebitda_m.clip(lo, hi)
base = P[P.year == P.gref - 1][["bvd_id", "ln_rev", "ebitda_m_w"]].rename(
    columns={"ln_rev": "x_lnrev", "ebitda_m_w": "x_ebitda"}
)
P = P.drop(columns=["ebitda_m_w"])
base2 = P[P.year == P.gref - 2][["bvd_id", "ln_rev"]].rename(columns={"ln_rev": "lnrev_m2"})
P = P.merge(base, on="bvd_id", how="left").merge(base2, on="bvd_id", how="left")

# pre-deal revenue growth
P["x_growth"] = P.x_lnrev - P.lnrev_m2

# firm id
P["firm"] = pd.factorize(P.bvd_id)[0]
P.to_csv("data/interim/estimation_panel.csv", index=False)
t = P[P.treated == 1].drop_duplicates("bvd_id")
c = P[P.treated == 0].drop_duplicates("bvd_id")
print("treated firms", len(t), " peers", len(c), " firm-years", len(P))
print("cohorts", t.g.value_counts().sort_index().to_dict())
print(
    "classifiable",
    int(t.classifiable.sum()),
    " specialist",
    int((t.specialist == 1).sum()),
    " generalist",
    int((t.specialist == 0).sum()),
)
print(
    "covariate coverage treated",
    t.x_lnrev.notna().mean().round(2),
    " peers",
    c.x_lnrev.notna().mean().round(2),
)
