"""Post hoc equivalence of the final model to the second expert reader (JMIR v13).

The manuscript reported that the model's Dice against reader 1 did not differ
significantly from reader 2's, and said that equivalence was not tested. This
script tests it with the same two one-sided tests (TOST) and the same ±0.02 Dice
margin as the training-configuration comparisons (jmir_stats_rework.tost), on the
paired per-case difference (model vs reader 1) - (reader 2 vs reader 1). It also
reports the smallest margin the data would support (the larger absolute bound of
the 90% CI). The test was chosen after the results were known: it is post hoc.

usage: python scripts/jmir_reader_equivalence.py
writes results/final_ensemble_reader2/equivalence.json
"""
from __future__ import annotations

import json
import os

import pandas as pd

from jmir_stats_rework import tost

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(PROJECT, "results", "final_ensemble_reader2")
MARGIN = 0.02


def main() -> None:
    df = pd.read_csv(os.path.join(RUN, "per_case.csv"), dtype={"case": str})
    out = {"margin": MARGIN, "post_hoc": True, "n": len(df)}
    for z in ("CG", "PZ"):
        diff = df[f"dice_{z}_model_vs_r1"] - df[f"dice_{z}_r1_vs_r2"]
        r = tost(diff, MARGIN)
        r["smallest_margin"] = max(abs(r["ci90"][0]), abs(r["ci90"][1]))
        out[z] = r
    json.dump(out, open(os.path.join(RUN, "equivalence.json"), "w"), indent=1)
    for z in ("CG", "PZ"):
        r = out[z]
        print(f"{z}: diff {r['mean_diff']:+.4f}, 90% CI {r['ci90'][0]:+.4f} to {r['ci90'][1]:+.4f}, "
              f"TOST P={r['tost_p']:.3f}, equivalent={r['equivalent']}, "
              f"smallest margin {r['smallest_margin']:.3f}")


if __name__ == "__main__":
    main()
