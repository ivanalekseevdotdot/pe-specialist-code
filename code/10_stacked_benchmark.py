"""benchmark: stacked regression as in spaenjers and steiner (2024)"""

import pandas as pd, numpy as np, warnings

warnings.filterwarnings("ignore")
import pyfixest as pf

P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# cap ratios at the 1st and 99th percentile of each year
for c in ["gross_m", "ebitda_m", "empc_r", "mat_r"]:
    lo = P.groupby("year")[c].transform(lambda x: x.quantile(0.01))
    hi = P.groupby("year")[c].transform(lambda x: x.quantile(0.99))
    P[c] = P[c].clip(lo, hi)
OUT = {
    "ln_rev": "Log revenue",
    "gross_m": "Gross margin",
    "ebitda_m": "EBITDA margin",
    "empc_r": "Labour cost / revenue",
    "mat_r": "Material cost / revenue",
    "ln_emp": "Log employees",
}
m = pd.read_csv("data/interim/peer_matches_stage1.csv", dtype=str)

# stacks. each deal with its peers, -5 to +5 years
T = P[P.g > 0]
C = P[P.g == 0]
info = T.drop_duplicates("bvd_id").set_index("bvd_id")
stacks = []
for b, r in info.iterrows():
    g = int(r.g)
    peers = m[m.target_bvd == b].peer_bvd
    blk = pd.concat([T[T.bvd_id == b].assign(pe=1), C[C.bvd_id.isin(peers)].assign(pe=0)])
    blk = blk[(blk.year >= g - 5) & (blk.year <= g + 5)].copy()
    blk["stack"] = b
    blk["post"] = (blk.year >= g).astype(int)
    blk["spec"] = r.specialist
    blk["share"] = r.lead_consumer_share
    stacks.append(blk)
S = pd.concat(stacks, ignore_index=True)

# fixed effect unit and interaction terms
S["unit"] = S["bvd_id"] + "_" + S["stack"]
S["pe_post"] = S.pe * S.post
S["spec_post"] = S.pe_post * (S.spec == 1)
S["gen_post"] = S.pe_post * (S.spec == 0)
S["uncl_post"] = S.pe_post * (S.spec.isna())
S["post_spec"] = S.post * (S.spec == 1)
S["post_gen"] = S.post * (S.spec == 0)
S["post_uncl"] = S.post * (S.spec.isna())

# demeaned consumer share of the lead sponsor
S["share_c"] = S.share - S.share[S.pe == 1].mean()
S["pe_post_share"] = S.pe_post * S.share_c.fillna(0)
S["post_share"] = S.post * S.share_c.fillna(0)
S.to_csv("data/interim/stacked_panel.csv", index=False)
rows = []

# f1 pooled, f2 by sponsor type, f3 interacted with consumer share
for y, lab in OUT.items():
    d = S.dropna(subset=[y])
    f1 = pf.feols(f"{y} ~ pe_post + post | unit + country^year", data=d, vcov={"CRV1": "stack"})
    f2 = pf.feols(
        f"{y} ~ spec_post + gen_post + uncl_post + post_spec + post_gen + post_uncl | unit + country^year",
        data=d,
        vcov={"CRV1": "stack"},
    )
    dc = d[d.spec.notna()]
    f3 = pf.feols(
        f"{y} ~ pe_post + pe_post_share + post + post_share | unit + country^year",
        data=dc,
        vcov={"CRV1": "stack"},
    )
    c1 = f1.coef()
    s1 = f1.se()
    c2 = f2.coef()
    s2 = f2.se()
    c3 = f3.coef()
    s3 = f3.se()
    # test specialist = generalist
    w = (
        f2.wald_test(R=np.array([[1, -1, 0, 0, 0, 0]]), q=np.array([0]))
        if hasattr(f2, "wald_test")
        else None
    )
    try:
        pval = float(w["pvalue"]) if isinstance(w, (pd.Series, dict)) else float(w.pvalue)
    except Exception:
        pval = np.nan
    rows.append(
        dict(
            outcome=lab,
            PE=c1["pe_post"],
            PE_se=s1["pe_post"],
            Spec=c2["spec_post"],
            Spec_se=s2["spec_post"],
            Gen=c2["gen_post"],
            Gen_se=s2["gen_post"],
            p_spec_eq_gen=pval,
            Share=c3["pe_post_share"],
            Share_se=s3["pe_post_share"],
            N=f1._N,
        )
    )
TW = pd.DataFrame(rows)
TW.to_csv("output/tables/twfe_stacked.csv", index=False)
print(TW.round(3).to_string())
