"""link capital iq targets to orbis and build the firm-year panels"""

import pandas as pd, sys, warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "code")
from orbis_io import read_orbis, to_long

# capital iq target to orbis id
m = pd.read_excel("data/raw/orbis/orbis_target_matches_2026-11-09.xlsx", "matches", dtype=str)

# crosswalk
cw = m.rename(columns={"your_reference_ciq_id": "ciq_target_id"})[["ciq_target_id", "bvd_id"]]
cw.to_csv("data/interim/orbis_target_crosswalk_2026-11-09.csv", index=False)

# firm-year panels with outcomes
to_long(read_orbis("data/raw/orbis/orbis_target_financials_2026-11-09.xlsx")).to_csv(
    "data/interim/target_panel_long.csv", index=False
)
to_long(read_orbis("data/raw/orbis/orbis_peer_financials_2026-11-09.xlsx")).to_csv(
    "data/interim/peer_panel_long.csv", index=False
)
print("crosswalk", cw.shape, "panels written")
