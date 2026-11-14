# data

the data comes from s&p capital iq and bureau van dijk orbis. both are licensed, so the files
are not part of this repository. to run the code, download the files below by hand and put
them in `data/raw/` with these names. the sample and the screens are described in the data
section of the paper.

## capital iq, in `data/raw/capitaliq/`

- `ciq_deals_2026-10-26.xlsx` the deal list, pe buyouts of branded consumer firms with target, buyers, date and target industry
- `ciq_sponsor_histories_1990_2012_2026-10-26.xlsx`, `ciq_sponsor_histories_2012_2022_2026-10-26.xlsx`, `ciq_sponsor_histories_2023_2026_2026-10-26.xlsx` all pe buyouts worldwide since 1990
- `sponsor_focus_chunks/ciq_ioi_universe_prefix1_2026-11-09.xlsx`, `sponsor_focus_chunks/ciq_ioi_universe_notprefix1_2026-11-09.xlsx` all investors in capital iq with their type and industries of interest

## orbis, in `data/raw/orbis/`

- `orbis_target_matches_2026-11-09.xlsx` one row per capital iq target with its orbis company id
- `orbis_target_financials_2026-11-09.xlsx` yearly accounts of the targets
- `peers_stage1/peers_stage1_revenue_part1.xlsx` to `part5` revenue by year for all candidate peers
- `orbis_peer_universe_batch1_2026-10-26.xlsx` to `batch4` an earlier, smaller download of candidate peers
- `orbis_peer_financials_2026-11-09.xlsx` yearly accounts of the matched peers
- `orbis_unresolved_buyers_guo_2026-11-09.tsv` current ultimate owner of the buyers that could not be traced in capital iq
- `unresolved_buyers_bvd.csv` hand-made list that links those buyers to their orbis id
