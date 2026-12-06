"""checks on the ebitda margin decline"""

import pandas as pd, numpy as np, warnings, sys
from scipy import stats

warnings.filterwarnings("ignore")
from differences import ATTgt
from differences.models.attgt.aggregate import get_att_and_if
from differences.models.attgt.utility_ntl import filter_ntl
import pyfixest as pf

P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# cap ratios at the 1st and 99th percentile of each year
for c in ["gross_m", "ebitda_m", "empc_r", "mat_r"]:
    lo = P.groupby("year")[c].transform(lambda x: x.quantile(0.01))
    hi = P.groupby("year")[c].transform(lambda x: x.quantile(0.99))
    P[c] = P[c].clip(lo, hi)

# type of accounts
P["fmt"] = P.consol.map({"U1": "U1", "U2": "U2", "C1": "C", "C2": "C"})
m = pd.read_csv("data/interim/peer_matches_stage1.csv", dtype=str)
OUT = {"ebitda_m": "EBITDA margin", "ln_rev": "Log revenue", "empc_r": "Labour cost / revenue"}


# estimator as in step 9. first=1 leaves the deal year out of the average
def cs(df, y, covs=("x_lnrev", "x_growth"), first=0):
    covs = list(covs)
    d = df[["firm", "year", "g", y] + covs].dropna().copy()
    d["cohort"] = d.g.replace(0, np.nan)
    d = d.set_index(["firm", "year"])
    a = ATTgt(data=d, cohort_column="cohort", base_period="varying")
    a.fit(
        formula=f"{y} ~ {' + '.join(covs)}",
        control_group="never_treated",
        est_method="dr",
        progress_bar=False,
    )
    s = a.aggregate("simple").iloc[0]
    if first == 0:
        return float(s.iloc[0]), float(s.iloc[1])
    # same effects per deal year and year, averaged from a later year on
    agg = a._result_dict["full_sample"]["aggregate_inst"]
    cells = filter_ntl(ntl=agg.ntl, relative_period_start_end=(first, None))
    att, inf = get_att_and_if(ntl=cells, weights=agg.weights, cohort_dummy_flag=True)
    inf = np.asarray(inf)
    return float(att), float(np.sqrt(np.sum(inf**2)) / len(inf))


rows = []

# (a) by type of accounts
for lab, f in [
    ("Single-entity accounts (U1)", "U1"),
    ("Unconsolidated, group files consolidated (U2)", "U2"),
    ("Consolidated accounts (C1/C2)", "C"),
]:
    d = P[P.fmt == f]
    r = dict(
        check=lab,
        estimator="CS",
        n_pe=d[d.g > 0].bvd_id.nunique(),
        n_peers=d[d.g == 0].bvd_id.nunique(),
    )
    for y, l in OUT.items():
        try:
            r[l], r[l + " se"] = cs(d, y)
        except Exception:
            r[l], r[l + " se"] = np.nan, np.nan
    rows.append(r)
    print(lab, "done", file=sys.stderr)

# main estimator without the deal year
r = dict(
    check="Drop the deal year",
    estimator="CS",
    n_pe=P[P.g > 0].bvd_id.nunique(),
    n_peers=P[P.g == 0].bvd_id.nunique(),
)
for y, l in OUT.items():
    r[l], r[l + " se"] = cs(P, y, first=1)
rows.append(r)

# (b) and (c) benchmark regression
T = P[P.g > 0]
C = P[P.g == 0]
info = T.drop_duplicates("bvd_id").set_index("bvd_id")


# stacked data, optionally other peers, no deal year, or one type of accounts
def stack(peer_sel=None, drop_deal_year=False, only=None):
    out = []
    for b, r in info.iterrows():
        if only is not None and r.fmt not in only:
            continue
        g = int(r.g)
        peers = list(m[m.target_bvd == b].peer_bvd)
        if peer_sel is not None:
            peers = peer_sel.get(b, [])
        blk = pd.concat([T[T.bvd_id == b].assign(pe=1), C[C.bvd_id.isin(peers)].assign(pe=0)])
        blk = blk[(blk.year >= g - 5) & (blk.year <= g + 5)].copy()
        if drop_deal_year:
            blk = blk[blk.year != g]
        blk["stack"] = b
        blk["post"] = (blk.year >= g).astype(int)
        out.append(blk)
    S = pd.concat(out, ignore_index=True)
    S["unit"] = S["bvd_id"] + "_" + S["stack"]
    S["pe_post"] = S.pe * S.post
    return S


# benchmark regression
def twfe(S, lab):
    r = dict(
        check=lab,
        estimator="Stacked TWFE",
        n_pe=S[S.pe == 1].bvd_id.nunique(),
        n_peers=S[S.pe == 0].bvd_id.nunique(),
    )
    for y, l in OUT.items():
        d = S.dropna(subset=[y])
        f = pf.feols(f"{y} ~ pe_post + post | unit + country^year", data=d, vcov={"CRV1": "stack"})
        r[l], r[l + " se"] = f.coef()["pe_post"], f.se()["pe_post"]
    rows.append(r)


twfe(stack(), "Baseline (all matched peers)")
twfe(stack(only=["U1"]), "Single-entity accounts (U1)")
twfe(stack(only=["U2"]), "Unconsolidated, group files consolidated (U2)")
twfe(stack(only=["C"]), "Consolidated accounts (C1/C2)")
twfe(stack(drop_deal_year=True), "Drop the deal year")

# (c) five peers closest in pre-deal ebitda margin
pre = P.set_index(["bvd_id", "year"]).ebitda_m
sel = {}
for b, r in info.iterrows():
    g = int(r.g)
    tm = pre.get((b, g - 1), np.nan)
    if np.isnan(tm):
        continue
    cand = [(p, pre.get((p, g - 1), np.nan)) for p in m[m.target_bvd == b].peer_bvd]
    cand = [(p, v) for p, v in cand if not np.isnan(v)]
    cand = sorted(cand, key=lambda t: abs(t[1] - tm))[:5]
    if cand:
        sel[b] = [p for p, _ in cand]
twfe(stack(peer_sel=sel), "Peers re-selected on pre-deal EBITDA margin")
R = pd.DataFrame(rows)
R.to_csv("output/tables/margin_checks.csv", index=False)
print(R.round(3).to_string())

# (d) deal-level change relative to peers
rel = lambda df, g: df.assign(e=df.year - g)
dl = []
for b, r in info.iterrows():
    g = int(r.g)
    t = rel(T[T.bvd_id == b], g)

    def chg(x):
        a = x[(x.e >= 1) & (x.e <= 3)].ebitda_m.mean()
        z = x[(x.e >= -3) & (x.e <= -1)].ebitda_m.mean()
        return a - z

    dt = chg(t)
    pc = [chg(rel(C[C.bvd_id == p], g)) for p in m[m.target_bvd == b].peer_bvd]
    pc = [x for x in pc if not np.isnan(x)]
    if np.isnan(dt) or len(pc) < 3:
        continue
    rv = t.set_index("e").ln_rev
    dl.append(
        dict(
            bvd_id=b,
            ciq_txn_id=r.ciq_txn_id,
            country=r.country,
            consol=r.consol,
            specialist=r.specialist,
            g=g,
            d_target=dt,
            d_peers=np.mean(pc),
            rel=dt - np.mean(pc),
            m_pre=t[(t.e >= -3) & (t.e <= -1)].ebitda_m.mean(),
            m_post=t[(t.e >= 1) & (t.e <= 3)].ebitda_m.mean(),
            rev_jump=rv.get(0, np.nan) - rv.get(-1, np.nan),
            d_empc=chg(t.assign(ebitda_m=t.empc_r)),
        )
    )
DL = pd.DataFrame(dl)
DL.to_csv("output/tables/margin_deal_level.csv", index=False)

# share negative and sign test
neg = (DL.rel < 0).sum()
n = len(DL)
p = stats.binomtest(int(neg), n, 0.5).pvalue
summ = dict(
    n=n,
    mean=DL.rel.mean(),
    median=DL.rel.median(),
    share_neg=neg / n,
    sign_p=p,
    mean_trim=stats.trim_mean(DL.rel, 0.05),
    corr_empc=DL[["rel", "d_empc"]].corr().iloc[0, 1],
)
pd.Series(summ).to_csv("output/tables/margin_deal_level_summary.csv")
print(pd.Series(summ).round(3).to_string())
print(DL.groupby("consol").rel.agg(["count", "mean", "median"]).round(3))

# (e) ten largest declines
Dd = pd.read_csv("data/interim/deal_sample_2014_2022.csv", dtype={"bvd_id": str})[
    ["ciq_txn_id", "target_name", "sponsor_names_mgr", "sponsor_names"]
]
top = DL.nsmallest(10, "rel").merge(Dd, on="ciq_txn_id", how="left")
top["sponsor"] = top.sponsor_names_mgr.fillna(top.sponsor_names)
top.to_csv("output/tables/margin_top10.csv", index=False)
print(
    top[
        [
            "target_name",
            "country",
            "g",
            "consol",
            "sponsor",
            "m_pre",
            "m_post",
            "d_peers",
            "rel",
            "rev_jump",
            "d_empc",
        ]
    ]
    .round(3)
    .to_string()
)
