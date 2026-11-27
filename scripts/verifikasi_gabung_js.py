#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Uji bahwa penggabungan di luar graf setara dengan ensemble PyTorch.

Peramban akan memanggil tiap berkas anggota secara terpisah, membalik
masukan untuk TTA, membalik kembali keluarannya, lalu merata-ratakan keenam
tampilan. Skrip ini mengerjakan langkah yang sama memakai onnxruntime dan
membandingkannya dengan SoftmaxEnsemble PyTorch pada kasus sungguhan.
"""

from __future__ import annotations

import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ensemble import SoftmaxEnsemble, load_member  # noqa: E402
from src.transforms import PreprocessingConfig, preprocess_case  # noqa: E402

AKAR_UJI = ("G:/My Drive/THESIS_PROSTATE158/dataset/test/extracted"
            "/prostate158_test/test")
KASUS = "001"
MODEL_DIR = os.path.join("..", "webapp-zona-prostat", "public", "models")
PRA = {"normalization": "per_volume", "z_resample": False,
       "spatial_mode": "crop_pad", "target_size": [442, 442]}


def main():
    t2 = nib.load(os.path.join(AKAR_UJI, KASUS, "t2.nii.gz"))
    mask = nib.load(os.path.join(AKAR_UJI, KASUS, "t2_anatomy_reader1.nii.gz"))
    vol, _, _ = preprocess_case(t2, mask, PreprocessingConfig.from_dict(PRA))
    D = vol.shape[2]
    x = torch.from_numpy(
        np.ascontiguousarray(vol.transpose(2, 0, 1))[:, None]).float()
    print("kasus {}  {} irisan".format(KASUS, D))

    with open(os.path.join(MODEL_DIR, "katalog.json"), encoding="utf-8") as fh:
        katalog = json.load(fh)

    jalur = [m["path"].replace("\\", "/") for m in json.load(
        open("results/e1_seed_selection/selection.json",
             encoding="utf-8"))["final_model"]["members"]]
    acuan_model = SoftmaxEnsemble(
        [load_member(p, device="cpu")[0] for p in jalur], tta_flip=True).eval()

    with torch.no_grad():
        acuan = torch.cat([acuan_model(x[i:i + 1]) for i in range(D)]).numpy()

    import onnxruntime as ort
    sesi = [ort.InferenceSession(os.path.join(MODEL_DIR, a["berkas"]),
                                 providers=["CPUExecutionProvider"])
            for a in katalog["anggota"]]

    # Sumbu H pada (N, C, H, W) adalah sumbu 2; itulah sumbu kiri-kanan RAS.
    SUMBU_H = 2
    t0 = time.perf_counter()
    gabung = np.zeros_like(acuan)
    for i in range(D):
        xi = x[i:i + 1].numpy()
        xi_balik = np.flip(xi, axis=SUMBU_H).copy()
        total = np.zeros((1, 3, 442, 442), dtype=np.float64)
        for s in sesi:
            total += s.run(["peluang"], {"irisan": xi})[0]
            p = s.run(["peluang"], {"irisan": xi_balik})[0]
            total += np.flip(p, axis=SUMBU_H)
        gabung[i] = (total / 6.0).astype(np.float32)
    dt = time.perf_counter() - t0

    selisih = float(np.max(np.abs(acuan - gabung)))
    beda = int((acuan.argmax(1) != gabung.argmax(1)).sum())
    n = int(acuan.argmax(1).size)
    print()
    print("gabung di luar graf vs ensemble PyTorch:")
    print("  selisih peluang maks : {:.3e}".format(selisih))
    print("  piksel argmax beda   : {} dari {} ({:.4f}%)".format(
        beda, n, 100.0 * beda / n))
    print("  waktu                : {:.1f} s total, {:.2f} s/irisan "
          "(CPU, 6 lintasan)".format(dt, dt / D))


if __name__ == "__main__":
    main()
