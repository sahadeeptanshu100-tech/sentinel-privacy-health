"""Write the synthetic cohorts used in the paper to CSV.

The pipeline regenerates these deterministically from a seed, so the CSVs are a
convenience copy for anyone who wants to inspect the data without running code.

    python data/export_cohort.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.data import FEATURE_NAMES, make_cohort  # noqa: E402

HEADER = ["seed", "client_id", "zone", "day", *FEATURE_NAMES,
          "ill_ground_truth", "self_reported_unwell", "confounder_ground_truth"]

for seed in (7, 8, 9):
    out = ROOT / "data" / f"synthetic_cohort_seed{seed}.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        n = 0
        for c in make_cohort(n_clients=120, seed=seed):
            for d, row in enumerate(c.raw):
                w.writerow([seed, c.client_id, c.zone, d, *[(round(float(v), 3) or 0.0) for v in row],
                            int(c.ill_day[d]), int(c.unwell[d]), int(c.confounded[d])])
                n += 1
    print(f"{out.name}: {n} rows")
