"""Checks of the compact (v11) manuscript: scripts/manuscript_compact_jmir.py."""
import importlib
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import manuscript_compact_jmir as mc  # noqa: E402

MAIN = {"Introduction", "Methods", "Results", "Discussion", "Pendahuluan", "Metode", "Hasil", "Pembahasan"}


def test_sentences_split_and_join_without_loss():
    t = "Dice was 0.862 (SD 0.050). The PZ was lower (P=.04). It held in 16 of 19 cases."
    assert len(mc.sentences(t)) == 3 and " ".join(mc.sentences(t)) == t


def test_compact_moves_whole_sentences_and_drops_an_emptied_subsection():
    B = [("h2", "Methods"), ("h3", "A"), ("p", "Keep one. Move two. Keep three."),
         ("h3", "B"), ("p", "Only sentence."), ("h2", "Results"), ("h3", "C"), ("p", "Stay.")]
    old = (mc.MOVES["en"], mc.SUFFIX["en"], mc.POINTER["en"])
    mc.MOVES["en"], mc.SUFFIX["en"], mc.POINTER["en"] = ["Move two", "Only sentence"], {"Stay": " (X)"}, ("Keep one", "See appendix.")
    try:
        C, moved = mc.compact(B, "en", extra=False)
    finally:
        mc.MOVES["en"], mc.SUFFIX["en"], mc.POINTER["en"] = old
    assert ("p", "Keep one. Keep three. See appendix.") in C
    assert ("h3", "B") not in C and ("p", "Stay (X).") in C
    assert moved == [("A", ["Move two."]), ("B", ["Only sentence."])]


def test_a_sentence_with_a_citation_is_refused():
    B = [("h2", "Methods"), ("h3", "A"), ("p", "Keep. Cited [@x]. End.")]
    old = (mc.MOVES["en"], mc.SUFFIX["en"], mc.POINTER["en"])
    mc.MOVES["en"], mc.SUFFIX["en"], mc.POINTER["en"] = ["Cited"], {}, ("Keep", "See.")
    try:
        with pytest.raises(RuntimeError):
            mc.compact(B, "en", extra=False)
    finally:
        mc.MOVES["en"], mc.SUFFIX["en"], mc.POINTER["en"] = old


@pytest.fixture(scope="module")
def built():
    import manuscript_numbers_jmir as mn
    N = mn.jmir_numbers(picai=True)
    out = {}
    for lang in ("en", "id"):
        B = importlib.import_module(f"manuscript_content_{lang}_jmir").build(N)
        out[lang] = (B,) + mc.compact(B, lang)
        out[lang + "_v12"] = (B,) + mc.compact(B, lang, extra=False)
    return out


def _words(blocks):
    sec, n = None, 0
    for k, v in blocks:
        if k == "h2":
            sec = v
        elif k == "p" and sec in MAIN:
            n += len(v.split())
    return n


def test_both_languages_move_the_same_sentences(built):
    # the v13 round (EXTRA) is English only, so compare the shared v12 set
    en = [s for _, ss in built["en_v12"][2] for s in ss]
    idn = [s for _, ss in built["id_v12"][2] for s in ss]
    assert len(en) == len(idn)
    digits = lambda s: sorted("".join(re.findall(r"\d", s)).replace("0", ""))  # noqa: E731
    # "The 2 ..." is "Kedua ..." in Indonesian: a number word, so 1 digit may differ.
    for a, b in zip(en, idn):
        da, db = digits(a), digits(b)
        assert da == db or (da == sorted(db + ["2"])), (a[:60], b[:60])


def test_nothing_is_lost_and_every_exhibit_is_still_cited(built):
    for lang, (B, C, moved) in built.items():
        lang = lang[:2]
        gone = sum(len(s.split()) for _, ss in moved for s in ss)
        assert 1000 < gone < (2400 if lang == "en" else 1400)
        assert _words(B) - _words(C) <= gone          # only the moved words left (pointers add a few)
        assert [b for b in B if b[0] in ("tbl", "fig", "refs")] == [b for b in C if b[0] in ("tbl", "fig", "refs")]
        text = " ".join(v for k, v in C if k == "p")
        t, f = ("Table", "Figure") if lang == "en" else ("Tabel", "Gambar")
        assert {int(x) for x in re.findall(t + r" (\d+)", text)} == set(range(1, 8))
        n_fig = sum(1 for k, _ in C if k == "fig")      # 8 since v12 (the 3D rendering)
        assert {int(x) for x in re.findall(f + r" (\d+)", text)} == set(range(1, n_fig + 1))
        assert all("[@" not in s for _, ss in moved for s in ss)
