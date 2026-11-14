"""standard errors clustered by lead sponsor"""

import pandas as pd, numpy as np, warnings, sys

warnings.filterwarnings("ignore")
from differences import ATTgt
import pyfixest as pf

P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# cap ratios at the 1st and 99th percentile of each year
for c in ["gross_m", "ebitda_m", "empc_r", "mat_r"]:
    lo = P.groupby("year")[c].transform(lambda x: x.quantile(0.01))
    hi = P.groupby("year")[c].transform(lambda x: x.quantile(0.99))
    P[c] = P[c].clip(lo, hi)

# cluster equals lead sponsor, or the firm itself
P["sponsor_cl"] = np.where(
    (P.g > 0) & P.lead_sponsor_id.notna(),
    "S" + P.lead_sponsor_id.astype(str),
    "F" + P.firm.astype(str),
)
OUT = {
    "ebitda_m": "EBITDA margin",
    "ln_rev": "Log revenue",
    "gross_m": "Gross margin",
    "empc_r": "Labour cost / revenue",
}
from differences.models.attgt.aggregate import simple_agg

CL = P.drop_duplicates("firm").set_index("firm").sponsor_cl


def cs(df, y):
    # cluster-robust std error from the influence function of the average effect
    d = df[["firm", "year", "g", y, "x_lnrev", "x_growth"]].dropna().copy()
    d["cohort"] = d.g.replace(0, np.nan)
    d = d.set_index(["firm", "year"]).sort_index()
    a = ATTgt(data=d, cohort_column="cohort", base_period="varying")
    a.fit(
        formula=f"{y} ~ x_lnrev + x_growth",
        control_group="never_treated",
        est_method="dr",
        progress_bar=False,
    )
    att, se = a.aggregate("simple").iloc[0].values[:2]
    inst = a._result_dict["full_sample"]["aggregate_inst"]
    IF = simple_agg(
        ntl=inst.ntl,
        weights=inst.weights,
        cohort_dummy_flag=inst.cohort_dummy_flag,
        strata=inst.strata,
    )[0].influence_func
    IF = np.asarray(IF.toarray() if hasattr(IF, "toarray") else IF).ravel()
    n = len(IF)
    ents = a._data_matrix.index.get_level_values(0).unique()
    assert len(ents) == n
    assert abs(np.sqrt(np.mean(IF**2) / n) - se) < 1e-9
    S = pd.Series(IF).groupby(CL.reindex(ents).values).sum()
    return float(att), float(se), float(np.sqrt((S**2).sum()) / n)


# treated groups
G = {
    "All PE": P,
    "Specialist": P[(P.g == 0) | (P.specialist == 1)],
    "Generalist": P[(P.g == 0) | (P.specialist == 0)],
}
rows = []
for y, l in OUT.items():
    res = {}
    for gname, df in G.items():
        a, s_f, s_c = cs(df, y)
        res[gname] = (a, s_c)
        rows.append(
            dict(
                estimator="CS",
                outcome=l,
                group=gname,
                att=a,
                se_default=s_f,
                se_sponsor=s_c,
                n_sponsors=df[df.g > 0].sponsor_cl.nunique(),
            )
        )
    a, b = res["Specialist"], res["Generalist"]
    rows.append(
        dict(
            estimator="CS",
            outcome=l,
            group="Spec - Gen",
            att=a[0] - b[0],
            se_sponsor=np.hypot(a[1], b[1]),
        )
    )
    print(l, "CS done", file=sys.stderr)

# stacked regression. clustered by stack and by sponsor
S = pd.read_csv(
    "data/interim/stacked_panel.csv", dtype={"bvd_id": str, "stack": str}, low_memory=False
)
sp = P[P.g > 0].drop_duplicates("bvd_id").set_index("bvd_id").sponsor_cl
S["sponsor_cl"] = S["stack"].map(sp)
for y, l in OUT.items():
    d = S.dropna(subset=[y])
    for cl in ["stack", "sponsor_cl"]:
        f1 = pf.feols(f"{y} ~ pe_post + post | unit + country^year", data=d, vcov={"CRV1": cl})
        f2 = pf.feols(
            f"{y} ~ spec_post + gen_post + uncl_post + post_spec + post_gen + post_uncl | unit + country^year",
            data=d,
            vcov={"CRV1": cl},
        )
        if cl == "stack":
            base = (f1.se()["pe_post"], f2.se()["spec_post"], f2.se()["gen_post"])
            continue
        w = f2.wald_test(R=np.array([[1, -1, 0, 0, 0, 0]]), q=np.array([0]))
        try:
            p = float(w["pvalue"])
        except Exception:
            p = float(np.asarray(w)[-1])
        c2 = f2.coef()
        s2 = f2.se()
        rows += [
            dict(
                estimator="Stacked TWFE",
                outcome=l,
                group="All PE",
                att=f1.coef()["pe_post"],
                se_default=base[0],
                se_sponsor=f1.se()["pe_post"],
                n_sponsors=d.sponsor_cl.nunique(),
            ),
            dict(
                estimator="Stacked TWFE",
                outcome=l,
                group="Specialist",
                att=c2["spec_post"],
                se_default=base[1],
                se_sponsor=s2["spec_post"],
            ),
            dict(
                estimator="Stacked TWFE",
                outcome=l,
                group="Generalist",
                att=c2["gen_post"],
                se_default=base[2],
                se_sponsor=s2["gen_post"],
            ),
            dict(
                estimator="Stacked TWFE",
                outcome=l,
                group="Spec - Gen",
                att=c2["spec_post"] - c2["gen_post"],
                p_sponsor=p,
            ),
        ]
R = pd.DataFrame(rows)
R.to_csv("output/tables/sponsor_cluster.csv", index=False)
print(R.round(3).to_string())
