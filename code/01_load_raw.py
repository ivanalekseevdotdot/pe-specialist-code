"""read the capital iq and orbis downloads and save them for later steps"""

import sys, glob, pandas as pd

sys.path.insert(0, "code")
from orbis_io import read_orbis

# capital iq pe buyouts, three files
parts = [
    pd.read_excel(f, sheet_name=0, header=4, dtype=str).iloc[2:]
    for f in sorted(glob.glob("data/raw/capitaliq/ciq_sponsor_histories_*.xlsx"))
]

# combine, one row per deal
h = pd.concat(parts).drop_duplicates("SPTR_CIQ_TRANSACTION_ID")
h.columns = ["target_name", "mi_txn", "ciq_txn", "ann_date", "buyer_ids", "target_ind"]
h[h.target_name.notna()].to_pickle("data/interim/ciq_pe_histories.pkl")

# orbis accounts of the targets
read_orbis("data/raw/orbis/orbis_target_financials_2026-11-09.xlsx").to_pickle(
    "data/interim/orbis_target_financials.pkl"
)

# orbis revenue of candidate peers
p = pd.concat(
    [read_orbis(f) for f in sorted(glob.glob("data/raw/orbis/peers_stage1/*.xlsx"))]
).drop_duplicates("BvD ID number")
p.to_pickle("data/interim/orbis_peers_stage1.pkl")

# earlier orbis list of candidate peers
old = pd.concat(
    [read_orbis(f) for f in sorted(glob.glob("data/raw/orbis/orbis_peer_universe_batch*.xlsx"))]
)
old.to_csv("data/interim/orbis_peer_universe_wide.csv", index=False)
