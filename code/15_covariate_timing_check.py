"""check with covariates measured in the same year for targets and peers"""

import pandas as pd, numpy as np, warnings, sys

warnings.filterwarnings("ignore")
from differences import ATTgt

P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# cap ratios at the 1st and 99th percentile of each year
for c in ["gross_m", "ebitda_m", "empc_r", "mat_r"]:
    lo = P.groupby("year")[c].transform(lambda x: x.quantile(0.01))
    hi = P.groupby("year")[c].transform(lambda x: x.quantile(0.99))
    P[c] = P[c].clip(lo, hi)

# log revenue by firm and year
L = P.set_index(["firm", "year"]).ln_rev


# each deal year separately, then combined. timed means covariates from the year before the deal year
def run(df, y, timed):
    num = den = 0
    var = 0
    n = 0
    for g in sorted(df[df.g > 0].g.unique()):
        d = df[(df.g == g) | (df.g == 0)].copy()
        if timed:
            a = L.xs(g - 1, level="year")
            b = (
                L.xs(g - 2, level="year")
                if (g - 2) in L.index.get_level_values("year")
                else pd.Series(dtype=float)
            )
            d["x1"] = d.firm.map(a)
            d["x2"] = d.firm.map(a - b)
        else:
            d["x1"] = d.x_lnrev
            d["x2"] = d.x_growth
        d = d[["firm", "year", "g", y, "x1", "x2"]].dropna()
        nt = d[d.g > 0].firm.nunique()
        if nt < 2:
            continue
        d["cohort"] = d.g.replace(0, np.nan)
        d = d.set_index(["firm", "year"])
        try:
            m = ATTgt(data=d, cohort_column="cohort", base_period="varying")
            m.fit(
                formula=f"{y} ~ x1 + x2",
                control_group="never_treated",
                est_method="dr",
                progress_bar=False,
            )
            s = m.aggregate("simple").iloc[0]
            att, se = float(s.iloc[0]), float(s.iloc[1])
        except Exception:
            continue
        if not np.isfinite(att):
            continue
        # weight = targets x post-deal years
        T = d.reset_index().query("year>=@g").year.nunique()
        w = nt * T
        num += w * att
        den += w
        var += (w * se) ** 2
        n += nt
    return num / den, np.sqrt(var) / den, n


G = {
    "All PE": P,
    "Specialist": P[(P.g == 0) | (P.specialist == 1)],
    "Generalist": P[(P.g == 0) | (P.specialist == 0)],
}
rows = []
for y, l in {
    "ebitda_m": "EBITDA margin",
    "ln_rev": "Log revenue",
    "gross_m": "Gross margin",
}.items():
    for gname, df in G.items():
        a = run(df, y, False)
        b = run(df, y, True)
        rows.append(
            dict(
                outcome=l,
                group=gname,
                att_original_timing=a[0],
                se_orig_approx=a[1],
                att_same_year_covariates=b[0],
                se_same_approx=b[1],
                n_orig=a[2],
                n_same=b[2],
            )
        )
    print(l, "done", file=sys.stderr)
R = pd.DataFrame(rows)
R.to_csv("output/tables/covariate_timing_check.csv", index=False)
print(R.round(3).to_string())
