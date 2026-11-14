"""add-on acquisitions by sponsor type"""

import pandas as pd, numpy as np
from scipy import stats

D = pd.read_csv("data/interim/deal_sample_2014_2022.csv", dtype=str)
P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# treated firms with id and deal date
t = (
    P[P.g > 0]
    .drop_duplicates("bvd_id")[["ciq_txn_id", "specialist"]]
    .merge(D[["ciq_txn_id", "target_id", "ann_date"]], on="ciq_txn_id", how="left")
)
t["ann"] = pd.to_datetime(t.ann_date)
h = pd.read_pickle("data/interim/ciq_pe_histories.pkl")
h["ann"] = pd.to_datetime(h.ann_date)
hl = h.assign(b=h.buyer_ids.str.split(";")).explode("b")
hl["b"] = hl.b.str.strip()

# later deals with the target as buyer, within five years
t["addons"] = [
    hl[
        (hl.b == str(r.target_id)) & (hl.ann > r.ann) & (hl.ann <= r.ann + pd.DateOffset(years=5))
    ].ciq_txn.nunique()
    for _, r in t.iterrows()
]
t["type"] = t.specialist.map({1.0: "Specialist", 0.0: "Generalist"}).fillna("Unclassified")

# add-ons by sponsor type
R = t.groupby("type").addons.agg(n="count", mean="mean", share_any=lambda x: (x > 0).mean())
R["mwu_p_spec_vs_gen"] = stats.mannwhitneyu(
    t[t.type == "Specialist"].addons, t[t.type == "Generalist"].addons
).pvalue
R.to_csv("output/tables/addon_check.csv")
print(R.round(3))

# (b) specialists vs generalists without add-ons
import warnings

warnings.filterwarnings("ignore")
from differences import ATTgt

# cap ratios at the 1st and 99th percentile of each year
for c in ["ebitda_m", "gross_m"]:
    lo = P.groupby("year")[c].transform(lambda x: x.quantile(0.01))
    hi = P.groupby("year")[c].transform(lambda x: x.quantile(0.99))
    P[c] = P[c].clip(lo, hi)
Q = P.merge(t[["ciq_txn_id", "addons"]], on="ciq_txn_id", how="left")
Q = Q[(Q.g == 0) | (Q.addons == 0)]


# estimator as in step 9
def cs(d, y):
    d = d[["firm", "year", "g", y, "x_lnrev", "x_growth"]].dropna().copy()
    d["cohort"] = d.g.replace(0, np.nan)
    d = d.set_index(["firm", "year"])
    a = ATTgt(data=d, cohort_column="cohort", base_period="varying")
    a.fit(
        formula=f"{y} ~ x_lnrev + x_growth",
        control_group="never_treated",
        est_method="dr",
        progress_bar=False,
    )
    s = a.aggregate("simple").iloc[0]
    return float(s.iloc[0]), float(s.iloc[1])


rows = []
for y, l in {
    "ebitda_m": "EBITDA margin",
    "ln_rev": "Log revenue",
    "gross_m": "Gross margin",
}.items():
    a = cs(Q[(Q.g == 0) | (Q.specialist == 1)], y)
    b = cs(Q[(Q.g == 0) | ((Q.specialist == 0) & (Q.classifiable == True))], y)
    rows.append(
        dict(
            outcome=l,
            spec=a[0],
            spec_se=a[1],
            gen=b[0],
            gen_se=b[1],
            diff=a[0] - b[0],
            diff_se=np.hypot(a[1], b[1]),
            n_spec=Q[(Q.g > 0) & (Q.specialist == 1)].bvd_id.nunique(),
            n_gen=Q[(Q.g > 0) & (Q.specialist == 0)].bvd_id.nunique(),
        )
    )
N = pd.DataFrame(rows)
N.to_csv("output/tables/no_addon_spec_gen.csv", index=False)
print(N.round(3).to_string())
