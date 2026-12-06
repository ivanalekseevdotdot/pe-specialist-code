# do specialist private equity sponsors create more value than generalist ones?

this repository contains the code for the advanced finance seminar paper written by me (ivan) and titled Do Specialist Private Equity Sponsors Create More Value?

our paper tries to answer the question of whether private equity sponsors that specialise in consumer companies improve
the operating performance of their targets more than generalist sponsors do. the sample that we use consists of private equity buyouts of branded consumer firms 2014-2022 in europe.

## data

the data that we use is sourced from s&p capital iq and bureau van dijk orbis. both of these platforms are licensed. hence, we cannot include the data in this public repository. see `data/README.md` for more info on data.

## how to run the project

to run the project first install python 3.12. then open a terminal in this folder and then run the code shown below.

    conda create -n pe-paper python=3.12 -y
    conda activate pe-paper
    pip install -r requirements.txt
    python code/run_all.py

all the tables are written to `output/tables`. all our figures are written to `output/figures`.

## the scripts

`code/run_all.py` runs the scripts in the order below

- `01_load_raw.py` reads the downloaded excel files
- `02_build_crosswalk_and_panels.py` links capital iq targets to orbis and builds the firm-year panels
- `03_resolve_sponsors.py` finds the pe sponsor behind each deal
- `04_resolve_via_orbis_owner.py` second pass for unresolved deals, using the current owner in orbis
- `05_build_deal_sample.py` builds the deal sample and classifies sponsors
- `06_match_peers.py` matches each deal to up to ten non-pe peers
- `07_build_panel.py` builds the estimation panel
- `08_subindustry_flags.py` sub-industry experience & sector flags
- `09_cs_main.py` main results and generation of the figure
- `10_stacked_benchmark.py` runs our benchmark stacked regression
- `11_sponsor_clustering.py` clusters the std errors by lead sponsor
- `12_cs_variants.py` this runs alternative specifications. also using alternative definitions and samples
- `13_margin_checks.py` does robustness checks on the fall in the ebitda margin
- `14_addon_check.py` does add-on acquisition checks
- `15_covariate_timing_check.py` timing of the covariates
- `16_tables.py` descriptive statistics and latex tables

`code/orbis_io.py` holds two helper functions for reading orbis files.
