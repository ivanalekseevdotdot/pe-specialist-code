"""run all steps in order: python code/run_all.py"""

import os, subprocess, sys, time

# run from the project folder
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

# output folders
for folder in ["data/interim", "output/tables", "output/figures"]:
    os.makedirs(folder, exist_ok=True)

STEPS = [
    "01_load_raw.py",
    "02_build_crosswalk_and_panels.py",
    "03_resolve_sponsors.py",
    "04_resolve_via_orbis_owner.py",
    "05_build_deal_sample.py",
    "06_match_peers.py",
    "07_build_panel.py",
    "08_subindustry_flags.py",
    "09_cs_main.py",
    "10_stacked_benchmark.py",
    "11_sponsor_clustering.py",
    "12_cs_variants.py",
    "13_margin_checks.py",
    "14_addon_check.py",
    "15_covariate_timing_check.py",
    "16_tables.py",
]

# check that the data is there
if not os.path.isdir("data/raw/capitaliq") or not os.path.isdir("data/raw/orbis"):
    sys.exit("The folders data/raw/capitaliq and data/raw/orbis are missing. See data/README.md.")

start = time.time()
for step in STEPS:
    print(f"=== {step}", flush=True)
    step_start = time.time()
    # save each step's printout
    os.makedirs("output/logs", exist_ok=True)
    with open(f"output/logs/{step[:-3]}.txt", "w") as log:
        # -u writes the printout straight away, faulthandler shows where a crash happened
        cmd = [sys.executable, "-u", "-X", "faulthandler", f"code/{step}"]
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        how = "crashed" if result.returncode < 0 else "failed"
        sys.exit(f"{step} {how}. See output/logs/{step[:-3]}.txt for the error message.")
    print(f"    finished in {time.time() - step_start:.0f} seconds", flush=True)

minutes = (time.time() - start) / 60
print(
    f"Done in {minutes:.0f} minutes. Tables are in output/tables, the figure is in output/figures."
)
