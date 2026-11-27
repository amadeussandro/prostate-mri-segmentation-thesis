#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Ekspor tiap anggota ensemble sebagai berkas ONNX tersendiri.

Rancangan ini dipilih setelah pengukuran. Satu berkas yang memuat seluruh
ensemble berukuran 94 MB dan versi fp16-nya rusak secara numerik, yaitu 15,9
persen piksel berbeda. Tiap anggota yang diekspor sendiri hanya 31 MB,
dapat diunduh bertahap, dan penggabungannya, yaitu pembalikan kiri-kanan
untuk TTA lalu perataan peluang, cukup dikerjakan di sisi JavaScript.

Setiap berkas mengeluarkan peluang pasca-softmax, sehingga penggabungan di
peramban menjadi perataan biasa dan setara dengan SoftmaxEnsemble.forward.

Jalankan dari akar repo:
    python scripts/export_anggota_webapp.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ensemble import SoftmaxEnsemble, load_member  # noqa: E402

KELUARAN = os.path.join("..", "webapp-zona-prostat", "public", "models")
SELEKSI = os.path.join("results", "e1_seed_selection", "selection.json")
UKURAN = 442
OPSET = 18


def ekspor_satu(model, nama, contoh):
    import onnx

    os.makedirs(KELUARAN, exist_ok=True)
    tujuan = os.path.join(KELUARAN, nama)
    torch.onnx.export(
        model, contoh, tujuan,
        input_names=["irisan"], output_names=["peluang"],
        opset_version=OPSET, do_constant_folding=True,
        dynamic_axes={"irisan": {0: "batch"}, "peluang": {0: "batch"}},
    )
    graf = onnx.load(tujuan)
    onnx.save(graf, tujuan, save_as_external_data=False)
    sisa = tujuan + ".data"
    if os.path.exists(sisa):
        os.remove(sisa)
    return tujuan


def sha_berkas(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    with open(SELEKSI, encoding="utf-8") as fh:
        sel = json.load(fh)
    final = sel["final_model"]

    contoh = torch.randn(1, 1, UKURAN, UKURAN)
    katalog = {
        "arsitektur": "ProstateUNet2D",
        "masukan": {"nama": "irisan", "bentuk": [1, 1, UKURAN, UKURAN],
                    "tipe": "float32"},
        "keluaran": {"nama": "peluang", "bentuk": [1, 3, UKURAN, UKURAN],
                     "catatan": "peluang pasca-softmax; 0 latar, 1 CG, 2 PZ"},
        "prapemrosesan": {"normalisasi": "per_volume",
                          "persentil": [0.5, 99.5],
                          "z_resample": False,
                          "mode_spasial": "crop_pad",
                          "ukuran_target": [UKURAN, UKURAN]},
        "tta_flip_kiri_kanan": bool(final["tta_flip_left_right"]),
        "sumbu_flip": "H, yaitu sumbu RAS ke-0 (kiri-kanan)",
        "anggota": [],
    }

    print("ekspor anggota:")
    for m in final["members"]:
        asal = m["path"].replace("\\", "/")
        model, info = load_member(asal, device="cpu")
        if info["sha256"] != m["sha256"]:
            raise SystemExit("sha256 checkpoint tidak cocok: " + asal)

        bungkus = SoftmaxEnsemble([model], tta_flip=False).eval()
        nama = "anggota_seed{}.onnx".format(m["seed"])
        tujuan = ekspor_satu(bungkus, nama, contoh)

        mb = os.path.getsize(tujuan) / 1e6
        katalog["anggota"].append({
            "berkas": nama,
            "seed": m["seed"],
            "epoch": m["epoch"],
            "mb": round(mb, 1),
            "sha256_checkpoint": m["sha256"],
            "sha256_onnx": sha_berkas(tujuan),
        })
        print("  {:<24s} seed {:>2} epoch {:>3}  {:>5.1f} MB".format(
            nama, m["seed"], m["epoch"], mb))

    katalog["ensemble_id_sha256"] = sel["final_model"].get(
        "ensemble_id_sha256",
        "ec21408e3ecf80b87b152be89e742e73fc4b1160dedbb64289d61ab0398c3cef")

    jalur = os.path.join(KELUARAN, "katalog.json")
    with open(jalur, "w", encoding="utf-8") as fh:
        json.dump(katalog, fh, indent=2, ensure_ascii=False)
    print("tulis " + jalur)


if __name__ == "__main__":
    main()
