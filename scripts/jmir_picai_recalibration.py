"""Exploratory: does a one-parameter volume correction let the usual PSA density
threshold transfer to the model's volumes? (JMIR v14, post hoc, not prespecified)

The PI-CAI analysis showed that PSA density from the model's whole-gland volume ranks
patients as well as PSA density from the reported volume, but that the model's smaller
volumes move patients above 0.15 ng/mL/mL. Here a single scale factor k (median ratio of
reported to model volume) is fitted on 2 centers and applied to the third, so that every
center is evaluated on data its correction never saw (leave-one-center-out). At 0.15
ng/mL/mL, sensitivity and specificity for csPCa and the number of patients classified
differently from the reported volume are compared before and after the correction. A
scale factor does not change the ranking, so the AUC is unchanged by construction.

usage: python scripts/jmir_picai_recalibration.py
writes results/picai_psad/recalibration.json
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(PROJECT, "results", "picai_psad")
THR = 0.15
SEED, B = 20261222, 10000


def wilson(k: int, n: int) -> list:
    if n == 0:
        return [float("nan")] * 2
    z, p = 1.959964, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def rates(pos: np.ndarray, y: np.ndarray) -> dict:
    tp, fn = int((pos & y).sum()), int((~pos & y).sum())
    tn, fp = int((~pos & ~y).sum()), int((pos & ~y).sum())
    return {"sensitivity": tp / (tp + fn), "sensitivity_ci": wilson(tp, tp + fn),
            "specificity": tn / (tn + fp), "specificity_ci": wilson(tn, tn + fp),
            "n_positive": int(pos.sum())}


def psad_pos(psa: np.ndarray, vol: np.ndarray) -> np.ndarray:
    # An empty segmentation (volume 0) ranks highest, as in the primary analysis.
    with np.errstate(divide="ignore"):
        return np.where(vol > 0, psa / np.where(vol > 0, vol, 1), np.inf) >= THR


def main() -> None:
    co = pd.read_csv(os.path.join(RUN, "cohort.csv"), dtype={"case": str})
    pc = pd.read_csv(os.path.join(RUN, "per_case.csv"), dtype={"case": str})
    df = co.merge(pc[["case", "wg_ml"]], on="case", how="inner")
    df = df[df["psa"].notna() & df["report_volume_ml"].notna() & (df["report_volume_ml"] > 0)]
    df = df.sort_values("mri_date").drop_duplicates("patient_id", keep="first")
    y = df["cspca"].astype(bool).to_numpy()
    out = {"post_hoc": True, "threshold": THR, "n": int(len(df)), "n_cspca": int(y.sum()),
           "by_center": {}}
    corrected = np.empty(len(df))
    for c in sorted(df["center"].unique()):
        fit = df[(df["center"] != c) & (df["wg_ml"] > 0)]
        k = float(np.median(fit["report_volume_ml"] / fit["wg_ml"]))
        m = (df["center"] == c).to_numpy()
        corrected[m] = df.loc[m, "wg_ml"].to_numpy() * k
        out["by_center"][c] = {"k_fitted_on_other_centers": k, "n": int(m.sum())}
    psa, rep, mod = (df[x].to_numpy() for x in ("psa", "report_volume_ml", "wg_ml"))
    pr, pm, pk = psad_pos(psa, rep), psad_pos(psa, mod), psad_pos(psa, corrected)
    out["report"], out["model"], out["model_corrected"] = rates(pr, y), rates(pm, y), rates(pk, y)
    out["discordant_with_report"] = {"model": int((pm != pr).sum()),
                                     "model_corrected": int((pk != pr).sum())}
    # paired bootstrap of (corrected - report) for sensitivity and specificity
    rng = np.random.default_rng(SEED)
    idx_pos, idx_neg = np.flatnonzero(y), np.flatnonzero(~y)
    ds, dp = [], []
    for _ in range(B):
        a = rng.choice(idx_pos, len(idx_pos))
        b = rng.choice(idx_neg, len(idx_neg))
        ds.append(pk[a].mean() - pr[a].mean())
        dp.append((~pk[b]).mean() - (~pr[b]).mean())
    out["corrected_minus_report"] = {
        "sensitivity": float(pk[y].mean() - pr[y].mean()),
        "sensitivity_ci95": [float(x) for x in np.percentile(ds, [2.5, 97.5])],
        "specificity": float((~pk[~y]).mean() - (~pr[~y]).mean()),
        "specificity_ci95": [float(x) for x in np.percentile(dp, [2.5, 97.5])],
    }
    for c in out["by_center"]:
        m = (df["center"] == c).to_numpy()
        out["by_center"][c].update({"report": rates(pr[m], y[m]),
                                    "model_corrected": rates(pk[m], y[m])})
    json.dump(out, open(os.path.join(RUN, "recalibration.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "report", "model", "model_corrected",
                                          "discordant_with_report", "corrected_minus_report")},
                     indent=1))
    for c, v in out["by_center"].items():
        print(c, round(v["k_fitted_on_other_centers"], 3), v["n"],
              "sens", round(v["report"]["sensitivity"], 3), round(v["model_corrected"]["sensitivity"], 3),
              "spec", round(v["report"]["specificity"], 3), round(v["model_corrected"]["specificity"], 3))


if __name__ == "__main__":
    main()
