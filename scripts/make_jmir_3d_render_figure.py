"""Figure: 3D surface rendering of a reconstructed segmentation (JMIR v12).

The supervisor asked for the reconstruction to be shown as a 3D result, the way
other papers display it. This renders the expert annotation (reader 1) and the
final model's reconstructed prediction for one held-out case as surfaces in
scanner (world) coordinates, from 3 viewpoints.

The case is chosen by a fixed rule, not by eye: the held-out case whose macro
Dice (mean of CG and PZ) is the median of the 19. Surfaces come from marching
cubes on each label; for display only, the mask is upsampled 4x across slices
(linear) and smoothed (Gaussian) to remove the slice steps. Volumes printed on the figure are
voxel counts times voxel volume, unsmoothed, the same as in the analysis.

usage: python scripts/make_jmir_3d_render_figure.py
"""
from __future__ import annotations

import csv
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from scipy.ndimage import gaussian_filter, zoom  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from skimage.measure import marching_cubes  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(PROJECT, "results", "final_ensemble_test")
TEST = r"G:\My Drive\THESIS_PROSTATE158\dataset\test\extracted\prostate158_test\test"
OUT = os.path.join(PROJECT, "results", "figures_jmir_v12", "F6_3d_render.png")

# Style after the supervisor's example: 2x2 framed panels A-D, smooth shaded surfaces,
# green tones (outer PZ light, inner CG darker).
LABELS = {1: ("CG", "#4f8f5b"), 2: ("PZ", "#cfe6b8")}
# World coordinates are RAS (nibabel): the camera at +y looks from the front, at -x from the left.
# Posterior views: the PZ lies behind the CG, so from behind the translucent PZ is in
# front, as in the example (matplotlib does not depth-sort between surfaces).
VIEWS = [("posterior", 15, -90), ("left posterior oblique", 20, -135)]
ZUP = 4   # through-plane upsampling before surface extraction, to remove the slice steps


def median_case() -> tuple[str, float]:
    rows = list(csv.DictReader(open(os.path.join(RUN, "metrics_per_case.csv"), encoding="utf8")))
    macro = {}
    for r in rows:
        if r["class_id"] in ("1", "2"):
            macro.setdefault(r["patient_id"], []).append(float(r["dice"]))
    m = {k: sum(v) / 2 for k, v in macro.items()}
    med = statistics.median_low(m.values())
    pid = [k for k, v in m.items() if v == med][0]
    return pid, med


def surfaces(img):
    data = np.asarray(img.dataobj).astype(np.int16)
    aff = img.affine
    vox_ml = abs(np.linalg.det(aff[:3, :3])) / 1000.0
    out = {}
    for lab in LABELS:
        mask = (data == lab).astype(np.float32)
        vol = float(mask.sum()) * vox_ml                    # from the unsmoothed voxels
        up = zoom(np.pad(mask, 2), (1, 1, ZUP), order=1)    # display only
        sm = gaussian_filter(up, sigma=(1.6, 1.6, 0.9 * ZUP))
        verts, faces, _n, _v = marching_cubes(sm, level=0.5)
        verts[:, 2] = verts[:, 2] / ZUP
        verts = verts - 2                                   # undo the padding
        world = (aff[:3, :3] @ verts.T).T + aff[:3, 3]      # voxel index -> scanner mm
        out[lab] = (world, faces, vol)
    return out


def draw(ax, surf, centre, half, elev, azim):
    ls = LightSource(azdeg=azim + 30, altdeg=40)
    for lab in (1, 2):                                      # inner CG first, PZ over it
        world, faces, _vol = surf[lab]
        pc = Poly3DCollection(world[faces] - centre, facecolors=LABELS[lab][1],
                              edgecolor="none", alpha=1.0 if lab == 1 else 0.6,
                              shade=True, lightsource=ls)
        ax.add_collection3d(pc)
    for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        set_lim(-half, half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def main() -> None:
    pid, med = median_case()
    ref = nib.load(os.path.join(TEST, pid, "t2_anatomy_reader1.nii.gz"))
    pred = nib.load(os.path.join(RUN, "reconstructions_3d", f"pred_{pid}.nii.gz"))
    if not np.allclose(ref.affine, pred.affine, atol=1e-4):
        raise RuntimeError("prediction and reference do not share an affine")
    rows = [("Expert", surfaces(ref)), ("Model", surfaces(pred))]
    allv = np.vstack([w for _, s in rows for w, _f, _v in s.values()])
    centre = (allv.max(0) + allv.min(0)) / 2
    half = (allv.max(0) - allv.min(0)).max() / 2 * 0.72

    fig = plt.figure(figsize=(6.4, 6.8), dpi=250)
    letters = iter("ABCD")
    for r, (title, surf) in enumerate(rows):
        for c, (vname, elev, azim) in enumerate(VIEWS):
            x0, y0, w, h = 0.03 + c * 0.485, 0.53 - r * 0.47, 0.455, 0.43
            fig.add_artist(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.02",
                                          transform=fig.transFigure, fc="none", ec="#555555", zorder=10,
                                          lw=1.0))
            ax = fig.add_axes([x0 + 0.01, y0 + 0.01, w - 0.02, h - 0.06], projection="3d")
            draw(ax, surf, centre, half, elev, azim)
            fig.text(x0 + 0.02, y0 + h - 0.015, next(letters), fontsize=13, fontweight="bold",
                     va="top")
            fig.text(x0 + w - 0.02, y0 + h - 0.02, f"{title}, {vname}", fontsize=7.5,
                     ha="right", va="top", color="#333333")
    vols = "    ".join(f"{t}: " + ", ".join(f"{LABELS[k][0]} {v:.1f} mL" for k, (_w, _f, v) in s.items())
                       for t, s in (("Expert", rows[0][1]), ("Model", rows[1][1])))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _n, c in LABELS.values()]
    fig.legend(handles, [n for n, _c in LABELS.values()], loc="lower left", ncol=2,
               frameon=False, fontsize=9, bbox_to_anchor=(0.03, 0.0))
    fig.text(0.97, 0.022, vols, ha="right", fontsize=7.5)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    # The manuscript reads the case and its volumes from here, not from the text.
    vol = {r: {LABELS[k][0]: round(v, 1) for k, (_w, _f, v) in s.items()}
           for r, (_t, s) in zip(("reference", "model"), rows)}
    json.dump({"case": pid, "macro_dice": round(med, 4), "rule": "median macro Dice, held-out",
               "volume_ml": vol}, open(OUT.replace(".png", ".json"), "w"), indent=1)
    print(f"case {pid} (median macro Dice {med:.3f}) -> {OUT}")


if __name__ == "__main__":
    main()
