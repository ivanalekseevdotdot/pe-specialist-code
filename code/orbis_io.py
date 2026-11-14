"""read orbis exports and reshape to a firm-year panel"""

import zipfile, io, re, pandas as pd, numpy as np

# orbis column names
METRICS = {
    "Operating revenue (Turnover) EUR": "rev",
    "EBITDA EUR": "ebitda",
    "Operating profit (loss) [EBIT] EUR": "ebit",
    "Material costs EUR": "mat",
    "Costs of employees EUR": "emp_cost",
    "Number of employees": "n_emp",
    "Total assets EUR": "ta",
    "Tangible fixed assets EUR": "tfa",
    "Depreciation & Amortization EUR": "da",
}


# fix a formatting error in orbis exports. then read
def read_orbis(path, sheet="Results"):
    zin = zipfile.ZipFile(path)
    buf = io.BytesIO()
    zout = zipfile.ZipFile(buf, "w")
    for it in zin.infolist():
        d = zin.read(it.filename)
        if it.filename == "xl/styles.xml":
            d = re.sub(rb'\sapplyNumFmt="[^"]*"', b"", d)
        zout.writestr(it, d)
    zout.close()
    buf.seek(0)
    return pd.read_excel(buf, sheet_name=sheet)


# wide (one column per variable and year) to long (one row per firm and year)
def to_long(w):
    w = w.drop_duplicates("BvD ID number")
    recs = []
    # columns with our variables
    for col in w.columns:
        m = re.match(r"(.*) (\d{4})$", str(col))
        if m and m.group(1) in METRICS:
            recs.append(
                pd.DataFrame(
                    {
                        "bvd_id": w["BvD ID number"].values,
                        "year": int(m.group(2)),
                        "var": METRICS[m.group(1)],
                        "val": pd.to_numeric(w[col], errors="coerce").values,
                    }
                )
            )
    l = (
        pd.concat(recs)
        .pivot_table(index=["bvd_id", "year"], columns="var", values="val")
        .reset_index()
    )
    # country, industry, type of accounts
    info = w[
        [
            "BvD ID number",
            "Country ISO code",
            "NACE Rev. 2, core code (4 digits)",
            "Consolidation code",
        ]
    ].copy()
    info.columns = ["bvd_id", "country", "nace4", "consol"]
    info["nace4"] = info.nace4.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4)
    for v in METRICS.values():
        if v not in l.columns:
            l[v] = np.nan
    l = l.merge(info, on="bvd_id", how="left")
    # outcomes
    pos = l.rev > 0
    l["ln_rev"] = np.where(pos, np.log(l.rev), np.nan)
    l["ebitda_m"] = np.where(pos, l.ebitda / l.rev, np.nan)
    l["gross_m"] = np.where(pos, (l.rev - l.mat) / l.rev, np.nan)
    l["mat_r"] = np.where(pos, l.mat / l.rev, np.nan)
    l["empc_r"] = np.where(pos, l.emp_cost / l.rev, np.nan)
    l["ln_emp"] = np.where(l.n_emp > 0, np.log(l.n_emp), np.nan)
    # ratios outside [-1, 2] set to missing
    for c in ["ebitda_m", "gross_m", "mat_r", "empc_r"]:
        l.loc[(l[c] < -1) | (l[c] > 2), c] = np.nan
    return l
