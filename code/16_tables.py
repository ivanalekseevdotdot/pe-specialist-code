"""descriptives and latex tables"""

import pandas as pd, numpy as np

P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# descriptives in the year before the deal
pre = P[P.year == P.gref - 1].copy()
pre["rev_m"] = pre.rev / 1e6
pre["grp"] = np.where(
    pre.g == 0,
    "Matched peers",
    np.where(
        pre.specialist == 1,
        "Specialist-backed",
        np.where(pre.specialist == 0, "Generalist-backed", "Unclassified sponsor"),
    ),
)
vars_ = {
    "rev_m": "Revenue (EUR m)",
    "n_emp": "Employees",
    "ebitda_m": "EBITDA margin",
    "gross_m": "Gross margin",
    "empc_r": "Labour cost / revenue",
    "x_growth": "Revenue growth (log)",
}


order = ["Specialist-backed", "Generalist-backed", "Unclassified sponsor", "Matched peers"]
rows = []
for v, l in vars_.items():
    r = {"Variable": l}
    for gname in order:
        x = pre[pre.grp == gname][v].replace([np.inf, -np.inf], np.nan).dropna()
        if v in ("ebitda_m", "gross_m", "empc_r"):
            x = x.clip(x.quantile(0.01), x.quantile(0.99))
        r[gname] = f"{x.median():,.2f}" if v not in ("n_emp",) else f"{x.median():,.0f}"
    rows.append(r)
r = {"Variable": "Firms"}
for gname in order:
    r[gname] = f"{pre[pre.grp==gname].bvd_id.nunique():,}"
rows.append(r)
D = pd.DataFrame(rows)
D.to_csv("output/tables/descriptives.csv", index=False)
print(D.to_string())
with open("output/tables/descriptives.tex", "w") as f:
    f.write(
        "\\begin{tabular}{lrrrr}\n\\toprule\n & Specialist & Generalist & Unclassified & Matched \\\\\n & backed & backed & sponsor & peers \\\\\n\\midrule\n"
    )
    for _, r in D.iterrows():
        f.write(f"{r.Variable} & " + " & ".join(r[g] for g in order) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# cohort and country table
t = P[P.g > 0].drop_duplicates("bvd_id")
ct = pd.crosstab(
    t.country, t.specialist.map({1.0: "Spec", 0.0: "Gen"}).fillna("Uncl."), margins=True
)
print(ct.sort_values("All", ascending=False).head(12))
yr = pd.crosstab(t.g, t.specialist.map({1.0: "Spec", 0.0: "Gen"}).fillna("Uncl."), margins=True)
print(yr)
with open("output/tables/cohorts.tex", "w") as f:
    f.write(
        "\\begin{tabular}{lrrrr}\n\\toprule\nDeal year & Specialist & Generalist & Unclassified & All \\\\\n\\midrule\n"
    )
    for i, r in yr.iterrows():
        f.write(
            f"{i} & {r.get('Spec',0)} & {r.get('Gen',0)} & {r.get('Uncl.',0)} & {r['All']} \\\\\n"
        )
    f.write("\\bottomrule\n\\end{tabular}\n")
top = ct.drop("All").sort_values("All", ascending=False)

# main cs table
T = pd.read_csv("output/tables/cs_main.csv")


def cell(a, s):
    t = a / s
    st = "***" if abs(t) > 2.576 else "**" if abs(t) > 1.96 else "*" if abs(t) > 1.645 else ""
    return f"{a:.3f}{st}", f"({s:.3f})"


outs = [
    "Log revenue",
    "Gross margin",
    "EBITDA margin",
    "Labour cost / revenue",
    "Material cost / revenue",
    "Log employees",
]
with open("output/tables/cs_main.tex", "w") as f:
    f.write(
        "\\begin{tabular}{l"
        + "c" * len(outs)
        + "}\n\\toprule\n & "
        + " & ".join(["Log", "Gross", "EBITDA", "Labour cost", "Material cost", "Log"])
        + " \\\\\n & "
        + " & ".join(["revenue", "margin", "margin", "/ revenue", "/ revenue", "employees"])
        + " \\\\\n\\midrule\n"
    )
    for gname, lab in [
        ("All PE", "All PE targets"),
        ("Specialist", "Specialist-backed"),
        ("Generalist", "Generalist-backed"),
        ("Spec - Gen", "Specialist $-$ generalist"),
    ]:
        a = []
        b = []
        for o in outs:
            r = T[(T.outcome == o) & (T.group == gname)].iloc[0]
            x, y = cell(r.att, r.se)
            a.append(x)
            b.append(y)
        f.write(lab + " & " + " & ".join(a) + " \\\\\n & " + " & ".join(b) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# twfe table
W = pd.read_csv("output/tables/twfe_stacked.csv").set_index("outcome")
with open("output/tables/twfe.tex", "w") as f:
    f.write(
        "\\begin{tabular}{l"
        + "c" * len(outs)
        + "}\n\\toprule\n & "
        + " & ".join(["Log", "Gross", "EBITDA", "Labour cost", "Material cost", "Log"])
        + " \\\\\n & "
        + " & ".join(["revenue", "margin", "margin", "/ revenue", "/ revenue", "employees"])
        + " \\\\\n\\midrule\n"
    )
    for k, lab in [
        ("PE", "PE $\\times$ Post (pooled)"),
        ("Spec", "Specialist PE $\\times$ Post"),
        ("Gen", "Generalist PE $\\times$ Post"),
        ("Share", "PE $\\times$ Post $\\times$ consumer share"),
    ]:
        a = []
        b = []
        for o in outs:
            x, y = cell(W.loc[o, k], W.loc[o, k + "_se"])
            a.append(x)
            b.append(y)
        f.write(lab + " & " + " & ".join(a) + " \\\\\n & " + " & ".join(b) + " \\\\\n")
    f.write(
        "\\midrule\n$p$-value: Spec = Gen & "
        + " & ".join(f"{W.loc[o,'p_spec_eq_gen']:.2f}" for o in outs)
        + " \\\\\n"
    )
    f.write(
        "Observations & "
        + " & ".join(f"{int(W.loc[o,'N']):,}" for o in outs)
        + " \\\\\n\\bottomrule\n\\end{tabular}\n"
    )

# variants table
V = pd.read_csv("output/tables/cs_variants.csv")
o4 = ["Log revenue", "Gross margin", "EBITDA margin", "Labour cost / revenue"]
with open("output/tables/cs_variants.tex", "w") as f:
    f.write(
        "\\begin{tabular}{lrcccc}\n\\toprule\nSpecification & $N_{PE}$ & Log revenue & Gross margin & EBITDA margin & Labour cost / rev. \\\\\n\\midrule\n"
    )
    for _, r in V.iterrows():
        cs = [cell(r[o], r[o + " se"]) for o in o4]
        lab = (
            r.variant.replace(">=", "$\\geq$")
            .replace("< ", "$<$ ")
            .replace("%", "\\%")
            .replace("2018-2022", "2018--2022")
        )
        f.write(
            f"{lab} & {r.n_treated} & "
            + " & ".join(c[0] for c in cs)
            + " \\\\\n & & "
            + " & ".join(c[1] for c in cs)
            + " \\\\\n"
        )
    f.write("\\bottomrule\n\\end{tabular}\n")
print("tables written")

# appendix tables
names = {
    "IT": "Italy",
    "FR": "France",
    "ES": "Spain",
    "GB": "United Kingdom",
    "SE": "Sweden",
    "DE": "Germany",
    "BE": "Belgium",
    "NL": "Netherlands",
    "PT": "Portugal",
    "CZ": "Czech Republic",
    "FI": "Finland",
    "NO": "Norway",
    "DK": "Denmark",
    "AT": "Austria",
    "IE": "Ireland",
    "GR": "Greece",
    "CH": "Switzerland",
    "SI": "Slovenia",
}
with open("output/tables/countries.tex", "w") as f:
    f.write(
        "\\begin{tabular}{lrrrr}\n\\toprule\nCountry & Specialist & Generalist & Unclassified & All \\\\\n\\midrule\n"
    )
    small = top[top["All"] < 5]
    for i, r in top[top["All"] >= 5].iterrows():
        f.write(
            f"{names.get(i,i)} & {r.get('Spec',0)} & {r.get('Gen',0)} & {r.get('Uncl.',0)} & {r['All']} \\\\\n"
        )
    f.write(
        f"Other ({len(small)} countries) & {small.get('Spec',pd.Series(dtype=int)).sum()} & {small.get('Gen',pd.Series(dtype=int)).sum()} & {small.get('Uncl.',pd.Series(dtype=int)).sum()} & {small['All'].sum()} \\\\\n"
    )
    f.write(
        f"\\midrule\nAll & {ct.loc['All'].get('Spec',0)} & {ct.loc['All'].get('Gen',0)} & {ct.loc['All'].get('Uncl.',0)} & {ct.loc['All','All']} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
    )

# effects by relative year
E = pd.read_csv("output/tables/cs_event.csv")
E[["key", "grp"]] = E.iloc[:, 0].str.split("|", expand=True)
E = E[(E.relative_period >= -5) & (E.relative_period <= 5)]


def star(a, s):
    z = abs(a / s) if s > 0 else 0
    return "***" if z > 2.576 else "**" if z > 1.96 else "*" if z > 1.645 else ""


with open("output/tables/event_coefs.tex", "w") as f:
    cols = [(k, g) for k in ["ebitda_m", "empc_r"] for g in ["All PE", "Specialist", "Generalist"]]
    f.write(
        "\\begin{tabular}{l"
        + "c" * 6
        + "}\n\\toprule\n & \\multicolumn{3}{c}{EBITDA margin} & \\multicolumn{3}{c}{Labour cost / revenue} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
    )
    f.write(
        "Years since deal & All PE & Specialist & Generalist & All PE & Specialist & Generalist \\\\\n\\midrule\n"
    )
    for e in range(-5, 6):
        a = []
        b = []
        for k, g in cols:
            r = E[(E.key == k) & (E.grp == g) & (E.relative_period == e)]
            if len(r):
                r = r.iloc[0]
                a.append(f"{r.att:.3f}{star(r.att,r.se)}")
                b.append(f"({r.se:.3f})")
            else:
                a.append("")
                b.append("")
        f.write(f"{e} & " + " & ".join(a) + " \\\\\n & " + " & ".join(b) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
print("appendix tables written")

# margin checks
import os

if os.path.exists("output/tables/margin_checks.csv"):
    M = pd.read_csv("output/tables/margin_checks.csv")
    o3 = ["EBITDA margin", "Log revenue", "Labour cost / revenue"]
    with open("output/tables/margin_checks.tex", "w") as f:
        f.write(
            "\\begin{tabular}{llrrccc}\n\\toprule\nCheck & Estimator & $N_{PE}$ & $N_{peers}$ & EBITDA margin & Log revenue & Labour cost / rev. \\\\\n\\midrule\n"
        )
        for _, r in M.iterrows():
            if r.estimator == "CS" and r.check.endswith("(U2)"):
                continue  # unstable, only 202 peers
            cs_ = [cell(r[o], r[o + " se"]) for o in o3]
            f.write(
                f"{r.check} & {r.estimator} & {r.n_pe} & {r.n_peers:,} & "
                + " & ".join(c[0] for c in cs_)
                + " \\\\\n & & & & "
                + " & ".join(c[1] for c in cs_)
                + " \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")
    T10 = pd.read_csv("output/tables/margin_top10.csv")
    esc = lambda x: str(x).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")
    with open("output/tables/margin_top10.tex", "w") as f:
        f.write(
            "\\begin{tabular}{p{4.2cm}lrlp{4.6cm}rrr}\n\\toprule\nTarget & Ctry & Year & Acc. & Sponsor & Margin pre & Margin post & Rel. change \\\\\n\\midrule\n"
        )
        for _, r in T10.iterrows():
            sp = esc(r.sponsor).split(";")[0]
            f.write(
                f"{esc(r.target_name)} & {r.country} & {int(r.g)} & {r.consol} & {sp} & {r.m_pre:.3f} & {r.m_post:.3f} & {r.rel:.3f} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")
print("margin tables written")

# sponsor-clustered standard errors
if os.path.exists("output/tables/sponsor_cluster.csv"):
    C = pd.read_csv("output/tables/sponsor_cluster.csv")
    oc = ["EBITDA margin", "Log revenue", "Gross margin", "Labour cost / revenue"]
    with open("output/tables/sponsor_cluster.tex", "w") as f:
        f.write(
            "\\begin{tabular}{llcccc}\n\\toprule\nEstimator & Group & EBITDA margin & Log revenue & Gross margin & Labour cost / rev. \\\\\n\\midrule\n"
        )
        for est in ["CS", "Stacked TWFE"]:
            for g in ["All PE", "Specialist", "Generalist", "Spec - Gen"]:
                a = []
                b = []
                for o in oc:
                    r = C[(C.estimator == est) & (C.outcome == o) & (C.group == g)].iloc[0]
                    if est == "Stacked TWFE" and g == "Spec - Gen":
                        a.append(f"{r.att:.3f}")
                        b.append(f"$p$ = {r.p_sponsor:.2f}")
                    else:
                        x, _ = cell(r.att, r.se_sponsor)
                        a.append(x)
                        b.append(f"[{r.se_sponsor:.3f}]")
                lab = g.replace("Spec - Gen", "Specialist $-$ generalist")
                f.write(
                    f"{est if g=='All PE' else ''} & {lab} & "
                    + " & ".join(a)
                    + " \\\\\n & & "
                    + " & ".join(b)
                    + " \\\\\n"
                )
            if est == "CS":
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
print("sponsor cluster table written")

# covariate timing and add-on checks
if os.path.exists("output/tables/covariate_timing_check.csv") and os.path.exists(
    "output/tables/no_addon_spec_gen.csv"
):
    K = pd.read_csv("output/tables/covariate_timing_check.csv")
    N = pd.read_csv("output/tables/no_addon_spec_gen.csv")
    oo = ["EBITDA margin", "Log revenue", "Gross margin"]
    with open("output/tables/timing_addon_checks.tex", "w") as f:
        f.write(
            "\\begin{tabular}{llccc}\n\\toprule\nCheck & Group & EBITDA margin & Log revenue & Gross margin \\\\\n\\midrule\n"
        )
        for i, g in enumerate(["All PE", "Specialist", "Generalist"]):
            cs_ = [
                cell(
                    K[(K.outcome == o) & (K.group == g)].att_same_year_covariates.iloc[0],
                    K[(K.outcome == o) & (K.group == g)].se_same_approx.iloc[0],
                )
                for o in oo
            ]
            f.write(
                ("Covariates measured in the same year" if i == 0 else "")
                + f" & {g} & "
                + " & ".join(c[0] for c in cs_)
                + " \\\\\n & & "
                + " & ".join(c[1] for c in cs_)
                + " \\\\\n"
            )
        f.write("\\midrule\n")
        for i, (g, a, s) in enumerate(
            [
                ("Specialist", "spec", "spec_se"),
                ("Generalist", "gen", "gen_se"),
                ("Specialist $-$ generalist", "diff", "diff_se"),
            ]
        ):
            cs_ = [cell(N[N.outcome == o][a].iloc[0], N[N.outcome == o][s].iloc[0]) for o in oo]
            f.write(
                ("Targets without recorded add-ons" if i == 0 else "")
                + f" & {g} & "
                + " & ".join(c[0] for c in cs_)
                + " \\\\\n & & "
                + " & ".join(c[1] for c in cs_)
                + " \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n")
    print("timing/add-on table written")
