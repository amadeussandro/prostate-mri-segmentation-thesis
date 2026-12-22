"""Compact version of the JMIR manuscript (v11): move detail to Multimedia Appendix 3.

The main text of v10 has about 8,000 words; the journal says a typical paper has
3,000 to 6,000. This module shortens it without rewriting anything: whole
sentences are moved out of the main text, verbatim, into a new section of
Multimedia Appendix 3, and the main text points to that appendix. No number,
table, figure, limitation or citation is dropped: a sentence that carries a
citation may not be moved, so the reference list is unchanged.

A moved sentence is named by the start of its text (`python
scripts/manuscript_compact_jmir.py en` prints every sentence and marks the moved
ones). The anchors are listed per language; tests/test_manuscript_compact.py checks
that the 2 languages move sentences with the same numbers in them.

usage (through the builder):
  python scripts/build_manuscript.py --jmir --picai --compact [--lang id] --out <file>
"""
from __future__ import annotations

import re
import sys

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
SECTION = {"Methods": "M", "Results": "R", "Discussion": "D",
           "Metode": "M", "Hasil": "R", "Pembahasan": "D"}

# Each moved sentence is named by the start of its text, which must match exactly one
# sentence of Methods, Results and Discussion (v12: positions broke whenever a sentence
# was added or split; a text anchor fails loudly instead of moving the wrong sentence).
MOVES = {
    "en": [
        "The collections are distribute",
        "Where an analysis was first ru",
        "The meaning of the label integ",
        "Its labels were matched to the",
        "Two cases were excluded, one w",
        "Prostate158 was acquired at a ",
        "Each level applied 2 3×3 convo",
        "Dropout of 0.2 was applied at ",
        "E3 is therefore a single-facto",
        "The 2 arms differed only in th",
        "No step read the test split.",
        "Both thresholds were fixed bef",
        "For each patient, the range of",
        "The rule has no parameters.",
        "One correction was recorded be",
        "An erratum written before any ",
        "Each image was converted from ",
        "Duplicates were identified as ",
        "The geometry check was applied",
        "Neither of these commonly reco",
        "For the single-seed model, bot",
        "Center cropping and loader-ord",
        "These are properties of this i",
        "The annotations are aligned wi",
        "The same images distributed in",
        "In the sensitivity analysis, 1",
        "Across that zone, 11.1% of pat",
        "The tail was shorter than with",
        "Recomputing CG Dice separately",
        "For the single-seed model, the values were 0.777 a",
        "Cases with CG HD95 above 30 mm",
        "For the PZ, the secondary rule",
        "With the final model it failed",
        "The final model reached 0.788 ",
        "On PROSTATEx, CG Dice correlat",
        "The PZ showed the same directi",
        "The internal cohort pointed th",
        "Relative volume error did not ",
        "All 1,440 images were converte",
        "Inference ran in 3 sessions fr",
        "No study failed the geometry c",
        "Whole-gland Dice against Bosma",
        "The 2 volumes classified 206 p",
        "Only 2 stated the grid on whic",
        "In preparing a public cohort, ",
        "Accuracy still fell out of dom",
        "Its finding that the anatomica",
        "In the sensitivity analysis, m",
        "The study has several strength",
        "It also has limitations.",
        "The final model also costs 6 f",
        "The cohorts also partly overla",
        "A prespecified connected-compo",
    ],
    "id": [
        "Koleksi tersebut didistribusik",
        "Bila suatu analisis pertama ka",
        "Makna bilangan label diverifik",
        "Labelnya dicocokkan dengan ser",
        "Dua kasus dikeluarkan, satu ka",
        "Prostate158 diakuisisi di inst",
        "Setiap tingkat menerapkan 2 ko",
        "Dropout 0,2 diterapkan pada bo",
        "Dengan demikian, E3 merupakan ",
        "Kedua lengan hanya berbeda pad",
        "Tidak ada langkah yang membaca",
        "Kedua ambang ditetapkan sebelu",
        "Untuk setiap pasien, dihitung ",
        "Aturan ini tidak memiliki para",
        "Satu koreksi dicatat sebelum i",
        "Sebuah erratum yang ditulis se",
        "Setiap citra dikonversi dari f",
        "Duplikat diidentifikasi sepert",
        "Pemeriksaan geometri diterapka",
        "Kedua intervensi yang umum dir",
        "Untuk model seed-tunggal, kedu",
        "Pemotongan di tengah dan penum",
        "Ini adalah sifat implementasi ",
        "Anotasinya sejajar dengan voxe",
        "Citra yang sama yang didistrib",
        "Dalam analisis sensitivitas, 1",
        "Pada zona tersebut, 11.1% pasa",
        "Ekor ini lebih pendek daripada",
        "Penghitungan ulang Dice CG ter",
        "Untuk model seed-tunggal, nilainya 0.777",
        "Kasus dengan HD95 CG di atas 3",
        "Untuk PZ, aturan sekunder pada",
        "Dengan model final, aturan ini",
        "Model final mencapai 0.788 dan",
        "Pada PROSTATEx, Dice CG berkor",
        "PZ menunjukkan arah yang sama ",
        "Kohort internal menunjukkan ar",
        "Kesalahan volume relatif tidak",
        "Seluruh 1440 citra berhasil di",
        "Inferensi berjalan dalam 3 ses",
        "Tidak ada studi yang gagal pem",
        "Dice seluruh kelenjar terhadap",
        "Kedua volume mengklasifikasika",
        "Hanya 2 studi yang menyatakan ",
        "Saat menyiapkan sebuah kohort ",
        "Akurasi tetap menurun di luar ",
        "Temuan bahwa pemeriksaan anato",
        "Dalam analisis sensitivitas, s",
        "Penelitian ini memiliki bebera",
        "Penelitian ini juga memiliki k",
        "Model final juga memerlukan 6 ",
        "Kohort-kohort tersebut juga se",
        "Aturan connected-component yan",
    ],
}
# v13 (English only): a second round that brings the main text from about 7,400 to about
# 6,600 words. Kept apart so that the English and Indonesian v12 sets stay comparable.
EXTRA = {
    "en": [
        "NCI-ISBI 2013 provides CG and ",
        "Overlap between the external c",
        "Of the NCI-ISBI 3 T examinatio",
        "The overlap does not affect an",
        "Because the mask transform is ",
        "The experiment was gated: the ",
        "For the final model, the harm ",
        "In PROSTATEx, a connected-comp",
        "Because that observation was p",
        "Only the axial T2-weighted ser",
        "The AUC of PSA density from th",
        "The primary end point was also",
        "Tests on the validation split ",
        "Training, and inference on PRO",
        "The 2.5D input did not improve",
        "The PZ combined high precision",
        "Post hoc, CG Dice was equivale",
        "The experiment also exposed a ",
        "All 40 NCI-ISBI masks from the",
        "A physical-space resampling, t",
        "All 204 reconstructions passed",
        "Of the 1,440 studies, 155 dupl",
        "None of these images was used ",
        "Without the 154 of them in the",
        "Augmentation and class weighti",
        "We did not derive a corrected ",
    ],
    "id": [],
}
# sentence start -> text put before the final period of that sentence
SUFFIX = {
    "en": {"Because Prostate158 provides n": " (Multimedia Appendix 3)", "Accuracy also depended on glan": " (Multimedia Appendix 3)"},
    "id": {"Karena Prostate158 tidak menye": " (Lampiran Multimedia 3)", "Akurasi juga bergantung pada u": " (Lampiran Multimedia 3)"},
}
# One sentence that tells the reader where the moved material is; appended to the
# paragraph that holds the anchored sentence.
POINTER = {
    "en": ("Where an analysis was first ru",
           "Methodological detail and secondary results that are not needed to follow the main findings are given in Multimedia Appendix 3."),
    "id": ("Bila suatu analisis pertama ka",
           "Rincian metodologis dan hasil sekunder yang tidak diperlukan untuk mengikuti temuan utama disajikan dalam Lampiran Multimedia 3."),
}
APPENDIX_TITLE = {"en": "Detail Moved From the Main Text",
                  "id": "Rincian yang Dipindahkan dari Naskah Utama"}


def sentences(text: str) -> list:
    return SPLIT.split(text.strip())


def walk(blocks):
    """Yield (block index, tag, subsection title) for every paragraph of Methods, Results, Discussion."""
    sec = title = None
    hi, pi = -1, 0
    for i, (kind, value) in enumerate(blocks):
        if kind == "h2":
            sec, hi, title = SECTION.get(value), -1, None
        elif kind == "h3":
            title, hi, pi = value, hi + 1, 0
        elif kind == "p" and sec and title:
            yield i, f"{sec}{hi}.{pi}", title
            pi += 1


def compact(blocks, lang: str, extra: bool = True):
    """Return (shortened blocks, [(subsection title, [moved sentences])])."""
    moves, suffix = MOVES[lang] + (EXTRA[lang] if extra else []), SUFFIX[lang]
    panchor, ptext = POINTER[lang]
    anchors = list(moves) + list(suffix) + [panchor]
    paras = [(i, title, sentences(blocks[i][1])) for i, _tag, title in walk(blocks)]
    hits = {a: [(i, p) for i, _t, ss in paras for p, s in enumerate(ss) if s.startswith(a)]
            for a in anchors}
    bad = {a: len(h) for a, h in hits.items() if len(h) != 1}
    if bad:
        raise RuntimeError(f"{lang}: each anchor must match exactly 1 sentence: {bad}")
    take = {hits[a][0] for a in moves}
    add = {hits[a][0]: s for a, s in suffix.items()}
    pi = hits[panchor][0][0]
    out, moved, emptied = list(blocks), [], set()
    for i, title, ss in paras:
        ss = list(ss)
        for (j, p), s in add.items():
            if j == i:
                if not ss[p].endswith("."):
                    raise RuntimeError(f"{lang}: sentence does not end with a period: {ss[p][:60]}")
                ss[p] = ss[p][:-1] + s + "."
        gone = [s for p, s in enumerate(ss) if (i, p) in take]
        for s in gone:
            if "[@" in s:
                raise RuntimeError(f"{lang}: a sentence with a citation may not be moved: {s[:60]}")
        if not gone and i not in {j for j, _ in add} and i != pi:
            continue
        if gone:
            if moved and moved[-1][0] == title:
                moved[-1][1].extend(gone)
            else:
                moved.append((title, gone))
        keep = [s for p, s in enumerate(ss) if (i, p) not in take]
        if i == pi:
            keep.append(ptext)
        if keep:
            out[i] = ("p", " ".join(keep))
        else:
            out[i] = None
            emptied.add(i)
    # A subsection whose every paragraph moved loses its heading too.
    for i, (kind, _) in enumerate(blocks):
        if kind != "h3":
            continue
        j = i + 1
        while j < len(blocks) and blocks[j][0] not in ("h2", "h3"):
            j += 1
        body = [k for k in range(i + 1, j)]
        if body and all(k in emptied for k in body):
            out[i] = None
    return [b for b in out if b is not None], moved


def appendix_blocks(moved, lang: str = "en"):
    """The new section of Multimedia Appendix 3: the moved sentences, verbatim, by subsection."""
    intro = {"en": "The sentences below stood in the main text of an earlier, longer version of "
                   "the article. They were moved here unchanged to shorten the main text. They "
                   "are grouped under the subsection they came from.",
             "id": "Kalimat-kalimat berikut semula berada di naskah utama pada versi artikel yang "
                   "lebih panjang. Kalimat tersebut dipindahkan ke sini tanpa perubahan untuk "
                   "memendekkan naskah utama, dan dikelompokkan menurut subbab asalnya."}[lang]
    blocks = [("h2", APPENDIX_TITLE[lang]), ("p", intro)]
    for title, ss in moved:
        blocks.append(("h3", title))
        blocks.append(("p", " ".join(ss)))
    return blocks


def numbers_in(text: str) -> list:
    """The numbers of a sentence, written the same way in both languages."""
    return sorted(n.replace(",", ".").rstrip(".") for n in re.findall(r"\d+(?:[.,]\d+)*", text))


if __name__ == "__main__":
    import importlib
    import manuscript_numbers_jmir as mn
    lang = sys.argv[1] if len(sys.argv) > 1 else "en"
    B = importlib.import_module(f"manuscript_content_{lang}_jmir").build(mn.jmir_numbers(picai=True))
    for i, tag, title in walk(B):
        ss = sentences(B[i][1])
        print(f"## {tag} [{title}] {sum(len(s.split()) for s in ss)}w")
        for p, s in enumerate(ss):
            mark = "*" if any(s.startswith(a) for a in MOVES[lang]) else " "
            print(f"  {mark}{p:2d} {len(s.split()):3d}{'@' if '[@' in s else ' '} {s}")
