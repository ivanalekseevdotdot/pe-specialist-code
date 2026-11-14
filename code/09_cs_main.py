"""main results: callaway-sant'anna, all pe and by sponsor type"""

import pandas as pd, numpy as np, warnings, sys

warnings.filterwarnings("ignore")
from differences import ATTgt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = pd.read_csv("data/interim/estimation_panel.csv", dtype={"bvd_id": str}, low_memory=False)

# outcomes
OUT = {
    "ln_rev": "Log revenue",
    "gross_m": "Gross margin",
    "ebitda_m": "EBITDA margin",
    "empc_r": "Labour cost / revenue",
    "mat_r": "Material cost / revenue",
    "ln_emp": "Log employees",
}

# cap ratios at the 1st and 99th percentile of each year
for c in ["gross_m", "ebitda_m", "empc_r", "mat_r"]:
    lo = P.groupby("year")[c].transform(lambda x: x.quantile(0.01))
    hi = P.groupby("year")[c].transform(lambda x: x.quantile(0.99))
    P[c] = P[c].clip(lo, hi)

# covariates
COV = "x_lnrev + x_growth"


# callaway-sant'anna for one outcome and one group
def run(df, y, method="dr", cov=True, control="never_treated"):
    d = df[["firm", "year", "g", y, "x_lnrev", "x_growth"]].dropna(subset=[y]).copy()
    if cov:
        d = d.dropna(subset=["x_lnrev", "x_growth"])
    # cohort means deal year. missing for never treated
    d["cohort"] = d.g.replace(0, np.nan)
    d = d.set_index(["firm", "year"])
    a = ATTgt(data=d, cohort_column="cohort", base_period="varying")
    f = f"{y} ~ {COV}" if cov else y
    a.fit(formula=f, control_group=control, est_method=method if cov else "reg", progress_bar=False)
    # average effect and effects by relative year
    simple = a.aggregate("simple")
    ev = a.aggregate("event")
    s = simple.iloc[0]
    e = ev.copy()
    e.columns = ["att", "se", "lo", "hi", "sig"][: len(e.columns)]
    s = pd.Series(s.values[:2], index=["att", "se"])
    # average pre (-5 to -2) and post (0 to 5) effects
    pre = e.loc[[k for k in e.index if -5 <= k <= -2]]
    post = e.loc[[k for k in e.index if 0 <= k <= 5]]
    return (
        dict(
            att=float(s.att),
            se=float(s.se),
            n_treated=int(df[df.g > 0].bvd_id.nunique()),
            pre_mean=float(pre.att.mean()),
            post_mean_0_5=float(post.att.mean()),
        ),
        e,
    )


# treated groups. each against all peers
groups = {
    "All PE": P,
    "Specialist": P[(P.g == 0) | (P.specialist == 1)],
    "Generalist": P[(P.g == 0) | (P.specialist == 0)],
}
rows = []
events = {}
for y, lab in OUT.items():
    for gname, df in groups.items():
        try:
            r, e = run(df, y)
        except Exception as ex:
            r, e = run(df, y, cov=False)
            r["note"] = "no-cov fallback: " + str(ex)[:60]
        r.update(outcome=lab, group=gname)
        rows.append(r)
        events[(y, gname)] = e
    print(y, "done", file=sys.stderr)
T = pd.DataFrame(rows)

# specialist minus generalist. std error assumes independence
for y, lab in OUT.items():
    a = T[(T.outcome == lab) & (T.group == "Specialist")].iloc[0]
    b = T[(T.outcome == lab) & (T.group == "Generalist")].iloc[0]
    T = pd.concat(
        [
            T,
            pd.DataFrame(
                [
                    dict(
                        outcome=lab,
                        group="Spec - Gen",
                        att=a.att - b.att,
                        se=np.sqrt(a.se**2 + b.se**2),
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
T["t"] = T.att / T.se
T.to_csv("output/tables/cs_main.csv", index=False)
pd.concat({f"{k[0]}|{k[1]}": v for k, v in events.items()}).to_csv("output/tables/cs_event.csv")
print(T[["outcome", "group", "att", "se", "t", "n_treated", "pre_mean"]].round(3).to_string())

# figure
fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
ax = ax.ravel()
for i, (y, lab) in enumerate(OUT.items()):
    for gname, col, off in [
        ("All PE", "0.2", 0),
        ("Specialist", "#1f77b4", -0.15),
        ("Generalist", "#d62728", 0.15),
    ]:
        e = events[(y, gname)]
        e = e.loc[[k for k in e.index if -5 <= k <= 5]]
        x = np.array(e.index) + off
        ax[i].errorbar(
            x,
            e.att,
            yerr=[e.att - e.lo, e.hi - e.att],
            fmt="o",
            ms=3,
            color=col,
            capsize=2,
            lw=0.8,
            label=gname,
        )
    ax[i].axhline(0, color="k", lw=0.6)
    ax[i].axvline(-0.5, color="k", lw=0.6, ls=":")
    ax[i].set_title(lab, fontsize=10)
    ax[i].set_xlabel("Years relative to buyout", fontsize=8)
ax[0].legend(fontsize=7, frameon=False)
plt.tight_layout()
plt.savefig("output/figures/cs_event_studies.png", dpi=200)
