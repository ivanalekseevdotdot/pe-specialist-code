"""robustness: other settings, definitions and samples"""

import pandas as pd, numpy as np, warnings, sys

warnings.filterwarnings("ignore")
from differences import ATTgt

P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# cap ratios at the 1st and 99th percentile of each year
for c in ["gross_m", "ebitda_m", "empc_r", "mat_r"]:
    lo = P.groupby("year")[c].transform(lambda x: x.quantile(0.01))
    hi = P.groupby("year")[c].transform(lambda x: x.quantile(0.99))
    P[c] = P[c].clip(lo, hi)


# estimator as in step 9. returns effect and std error
# rcs=False uses each firm's own change. the default compares group averages
def run(df, y, cov=True, control="never_treated", covs=("x_lnrev", "x_growth"), rcs=None):
    covs = list(covs)
    d = df[["firm", "year", "g", y] + covs].dropna(subset=[y]).copy()
    if cov:
        d = d.dropna(subset=covs)
    d["cohort"] = d.g.replace(0, np.nan)
    d = d.set_index(["firm", "year"])
    a = ATTgt(data=d, cohort_column="cohort", base_period="varying")
    a.fit(
        formula=f"{y} ~ {' + '.join(covs)}" if cov else y,
        control_group=control,
        est_method="dr" if cov else "reg",
        as_repeated_cross_section=rcs,
        progress_bar=False,
    )
    s = a.aggregate("simple").iloc[0]
    return float(s.iloc[0]), float(s.iloc[1])


OUT = {
    "ln_rev": "Log revenue",
    "gross_m": "Gross margin",
    "ebitda_m": "EBITDA margin",
    "empc_r": "Labour cost / revenue",
}

# sub-industry experience and non-branded flag
F = pd.read_csv("data/interim/subindustry_flags.csv", dtype={"bvd_id": str})
P = P.merge(F[["bvd_id", "prior_same_sub", "non_branded"]], on="bvd_id", how="left")
P["nb"] = P.non_branded.astype(str).eq("True")

# highest consumer share among sponsors, and how sponsors were found
DS = pd.read_csv("data/interim/deal_sample_2014_2022.csv", dtype=str)[
    ["ciq_txn_id", "max_consumer_share_5plus", "resolution"]
]
DS["max_share"] = pd.to_numeric(DS.max_consumer_share_5plus, errors="coerce")

# strict means every buyer is an investor or traced through an earlier buyout
DS["strict_id"] = DS.resolution.fillna("").apply(
    lambda r: all(x in ("direct_investor", "via_platform") for x in r.split(";")) and r != ""
)
# platform means a sponsor is found through an earlier buyout of the buyer
DS["platform"] = DS.resolution.fillna("").apply(lambda r: "via_platform" in r.split(";"))
P = P.merge(DS[["ciq_txn_id", "max_share", "strict_id", "platform"]], on="ciq_txn_id", how="left")
P["strict_id"] = P.strict_id.fillna(False).astype(bool)
P["platform"] = P.platform.fillna(False).astype(bool)

# 25% cutoff
P["spec25"] = np.where(
    P.classifiable == True, (P.lead_consumer_share >= 0.25).astype(float), np.nan
)

# variants: name, sample, settings
V = {
    "Baseline: all PE (DR, never-treated)": (P, {}),
    "No covariates (outcome regression)": (P, {"cov": False}),
    "Add pre-deal EBITDA margin as covariate": (P, {"covs": ("x_lnrev", "x_growth", "x_ebitda")}),
    "Not-yet-treated controls (PE targets only)": (P[P.g > 0], {"control": "not_yet_treated"}),
    "Within-firm changes: all PE": (P, {"rcs": False}),
    "Within-firm changes: specialist (share >= 20%)": (
        P[(P.g == 0) | (P.specialist == 1)],
        {"rcs": False},
    ),
    "Within-firm changes: generalist (share < 20%)": (
        P[(P.g == 0) | ((P.specialist == 0) & (P.classifiable == True))],
        {"rcs": False},
    ),
    "Drop deals resolved via current Orbis owner": (P[~(P.via_guo == True)], {}),
    "Specialist (stated consumer focus)": (P[(P.g == 0) | (P.any_stated_consumer_focus == 1)], {}),
    "Non-specialist (stated focus, other)": (
        P[(P.g == 0) | (P.any_stated_consumer_focus == 0)],
        {},
    ),
    "Specialist (consumer share >= 25%)": (P[(P.g == 0) | (P.spec25 == 1)], {}),
    "Generalist (consumer share < 25%)": (P[(P.g == 0) | (P.spec25 == 0)], {}),
    "Excluding Italy: specialist (share >= 20%)": (
        P[(P.country != "IT") & ((P.g == 0) | (P.specialist == 1))],
        {},
    ),
    "Excluding Italy: generalist (share < 20%)": (
        P[(P.country != "IT") & ((P.g == 0) | ((P.specialist == 0) & (P.classifiable == True)))],
        {},
    ),
    "Sub-industry specialist (>= 2 prior deals in same sub-industry)": (
        P[(P.g == 0) | ((P.classifiable == True) & (P.prior_same_sub >= 2))],
        {},
    ),
    "Sub-industry generalist (< 2 prior deals in same sub-industry)": (
        P[(P.g == 0) | ((P.classifiable == True) & (P.prior_same_sub < 2))],
        {},
    ),
    "Sub-industry specialist (>= 3 prior deals in same sub-industry)": (
        P[(P.g == 0) | ((P.classifiable == True) & (P.prior_same_sub >= 3))],
        {},
    ),
    "Sub-industry generalist (< 3 prior deals in same sub-industry)": (
        P[(P.g == 0) | ((P.classifiable == True) & (P.prior_same_sub < 3))],
        {},
    ),
    "Excl. homebuilding and agriculture: all PE": (P[~((P.g > 0) & P.nb)], {}),
    "Excl. homebuilding and agriculture: specialist (share >= 20%)": (
        P[(P.g == 0) | ((P.specialist == 1) & ~P.nb)],
        {},
    ),
    "Excl. homebuilding and agriculture: generalist (share < 20%)": (
        P[(P.g == 0) | ((P.specialist == 0) & (P.classifiable == True) & ~P.nb)],
        {},
    ),
    "Specialist (consumer share >= 30%)": (
        P[(P.g == 0) | ((P.classifiable == True) & (P.lead_consumer_share >= 0.30))],
        {},
    ),
    "Generalist (consumer share < 30%)": (
        P[(P.g == 0) | ((P.classifiable == True) & (P.lead_consumer_share < 0.30))],
        {},
    ),
    "Any sponsor specialist (highest share among sponsors >= 20%)": (
        P[(P.g == 0) | (P.max_share >= 0.20)],
        {},
    ),
    "No sponsor specialist (highest share among sponsors < 20%)": (
        P[(P.g == 0) | (P.max_share < 0.20)],
        {},
    ),
    "Strict sponsor identification: all PE": (P[(P.g == 0) | P.strict_id], {}),
    "Strict sponsor identification: specialist (share >= 20%)": (
        P[(P.g == 0) | (P.strict_id & (P.specialist == 1))],
        {},
    ),
    "Strict sponsor identification: generalist (share < 20%)": (
        P[(P.g == 0) | (P.strict_id & (P.specialist == 0) & (P.classifiable == True))],
        {},
    ),
    "No sponsor found through an earlier buyout: all PE": (P[(P.g == 0) | ~P.platform], {}),
    "No sponsor found through an earlier buyout: specialist (share >= 20%)": (
        P[(P.g == 0) | (~P.platform & (P.specialist == 1))],
        {},
    ),
    "No sponsor found through an earlier buyout: generalist (share < 20%)": (
        P[(P.g == 0) | (~P.platform & (P.specialist == 0) & (P.classifiable == True))],
        {},
    ),
    "Cohorts 2018-2022 only": (P[(P.g == 0) | (P.g >= 2018)], {}),
}

# estimate
rows = []
for name, (df, kw) in V.items():
    r = dict(variant=name, n_treated=int(df[df.g > 0].bvd_id.nunique()))
    for y, lab in OUT.items():
        try:
            a, s = run(df, y, **kw)
        except Exception:
            a, s = np.nan, np.nan
        r[lab] = a
        r[lab + " se"] = s
    rows.append(r)
    print(name, "done", file=sys.stderr)
R = pd.DataFrame(rows)
R.to_csv("output/tables/cs_variants.csv", index=False)
print(R.round(3).to_string())
