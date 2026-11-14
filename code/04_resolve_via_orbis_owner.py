"""second pass for unresolved deals. using the buyer's current owner in orbis"""

import pandas as pd, re, glob
from collections import Counter

# current ultimate owner of unresolved buyers
g = pd.read_csv("data/raw/orbis/orbis_unresolved_buyers_guo_2026-11-09.tsv", sep="\t", dtype=str)
b = pd.read_csv("data/raw/orbis/unresolved_buyers_bvd.csv", dtype=str)
g = b.merge(g, on="buyer_bvd", how="left")

# fund or holding vehicle names
fund = re.compile(
    r"(L\.?P\.?$|SCSP|SICAV|F\.C\.R|FUND|CAPITAL|PARTNERS|EQUITY|SGR|TOPCO|LUXCO|INVESTINDUSTRIAL|PERMIRA)",
    re.I,
)
pe_types = {"Private equity firm", "Venture capital"}

# two owners looked up by hand
ALIAS = {
    "GORES TRUST DATED JANUARY 26, 1999, AS AMENDED": "Platinum Equity",  # trust of platinum equity's founder
    "SPRING LUXCO TOPCO S.À R.L": "EQT",
}  # eqt ix holding of oterra


# is the owner a pe firm
def is_pe(r):
    n = str(r.guo_name)
    return (
        (r.guo_type in pe_types)
        or (n in ALIAS)
        or (
            r.guo_type == "Mutual and pension fund, nominee, trust, trustee"
            and bool(fund.search(n))
            and "WESTON" not in n
        )
        or (r.guo_type == "Corporate" and bool(re.search(r"TOPCO|LUXCO", n)))
    )


g["guo_is_pe"] = g.apply(is_pe, axis=1)

# match owner to a capital iq investor by first distinctive word
u = pd.concat(
    [
        pd.read_excel(f, header=2, dtype=str).iloc[3:]
        for f in sorted(glob.glob("data/raw/capitaliq/sponsor_focus_chunks/*.xlsx"))
    ]
)
u = u[u["Entity ID"].notna()]
u["Entity ID"] = u["Entity ID"].str.replace(r"\.0$", "", regex=True)
u = u[u["Company Type"].ne("Private Fund")]
h = pd.read_pickle("data/interim/ciq_pe_histories.pkl")
nbuy = Counter(i.strip() for ids in h.buyer_ids.dropna() for i in str(ids).split(";"))
STOP = {"MR", "THE", "FONDO", "FUND", "CAPITAL", "TRUST", "GROUP", "HOLDINGS", "INVESTMENT"}


def key(n):
    n = ALIAS.get(n, n)
    toks = [
        t for t in re.sub(r"[^A-Za-z ]", " ", n).upper().split() if t not in STOP and len(t) >= 4
    ]
    return toks[0] if toks else None


# ambiguous cases, fixed search phrase
PHRASE = {
    "SUN CAPITAL PARTNERS, INC.": "Sun Capital Partners",
    "PROA CAPITAL IBERIAN BUYOUT FUND III, F.C.R.": "ProA Capital",
    "SPRING LUXCO TOPCO S.À R.L": "EQT",
    "GORES TRUST DATED JANUARY 26, 1999, AS AMENDED": "Platinum Equity",
    "PLATINUM EQUITY SMALL CAP FUND INTERNATIONAL II (CAYMAN) L.P.": "Platinum Equity",
}
EXCLUDE = {
    "INVESTMENT AB LATOUR",
    "FNB EUROPE FUND S L P",
}  # industrial holding / unidentifiable vehicle


def match(n):
    if n in EXCLUDE:
        return None, None
    if n in PHRASE:
        c = u[u["Entity Name"].str.contains(PHRASE[n], case=False, regex=False, na=False)]
        c = c[~c["Entity Name"].str.contains(r"\(", regex=True)]  # drop listed share classes
        if c.empty:
            return None, None
        c = c.assign(k=c["Entity ID"].map(lambda x: nbuy.get(x, 0))).sort_values(
            "k", ascending=False
        )
        return c["Entity ID"].iloc[0], c["Entity Name"].iloc[0]
    k = key(n)
    if not k:
        return None, None
    c = u[
        u["Entity Name"]
        .str.upper()
        .str.contains(r"\b" + re.escape(k) + r"\b", regex=True, na=False)
    ]
    if c.empty:
        return None, None
    c = c.assign(k=c["Entity ID"].map(lambda x: nbuy.get(x, 0))).sort_values("k", ascending=False)
    return c["Entity ID"].iloc[0], c["Entity Name"].iloc[0]


g[["guo_ciq_id", "guo_ciq_name"]] = g.apply(
    lambda r: pd.Series(match(r.guo_name) if r.guo_is_pe else (None, None)), axis=1
)

# add new sponsors to the deal table
o = pd.read_csv("data/interim/deal_sponsors_resolved.csv", dtype=str)
add = g[g.guo_ciq_id.notna()].set_index("buyer_id")
n = 0
for i, r in o.iterrows():
    if str(r.n_sponsors) != "0":
        continue
    ids = [x.strip() for x in str(r.buyer_ids).split(";") if x.strip()]
    hit = [add.loc[x] for x in ids if x in add.index]
    if hit:
        o.at[i, "sponsor_ids"] = ";".join(h_.guo_ciq_id for h_ in hit)
        o.at[i, "sponsor_ids_mgr"] = o.at[i, "sponsor_ids"]
        o.at[i, "sponsor_names"] = "; ".join(h_.guo_ciq_name for h_ in hit)
        o.at[i, "sponsor_names_mgr"] = o.at[i, "sponsor_names"]
        o.at[i, "n_sponsors"] = str(len(hit))
        o.at[i, "resolution"] = str(r.resolution) + ";via_orbis_guo"
        n += 1
o.to_csv("data/interim/deal_sponsors_resolved.csv", index=False)
print("deals newly resolved", n)
