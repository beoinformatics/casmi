import numpy as np

from casmi.chem import ion_mz
from casmi.formula_words import annotate, dbe, vocabulary, word_label

GLUCOSE = "C6H12O6"  # 180.0634


def test_vocabulary_is_sub_compositions_of_s():
    v = vocabulary(GLUCOSE, ion_mz(180.06339, "[M+H]+"), "[M+H]+")
    assert (v.counts <= v.s_counts).all() and (v.counts >= 0).all()
    assert (
        len({tuple(c) for c in v.counts[v.carrier == 0]}) == (v.carrier == 0).sum()
    )  # unique words
    assert (v.loss() >= 0).all()


def test_water_loss_annotated_once():
    # [M+H-H2O]+ of glucose: C6H11O5+, m/z 163.0601; [f+H]+ and the radical (f+H).+ coincide
    prec = ion_mz(180.06339, "[M+H]+")
    v = vocabulary(GLUCOSE, prec, "[M+H]+")
    a = annotate(v, [163.06010])
    assert a.n_alt[0] == 1
    assert word_label(v, int(a.word[0]), int(a.h[0])) == "C6H11O5+"


def test_sodium_retained_word():
    prec = ion_mz(180.06339, "[M+Na]+")
    v = vocabulary(GLUCOSE, prec, "[M+Na]+")
    # [M+Na-H2O]+ = C6H10O5Na+, 185.0420
    a = annotate(v, [185.04204])
    labels = {word_label(v, int(k), int(h)) for k, h in zip(a.word, a.h, strict=True)}
    assert "C6H10O5Na+" in labels


def test_dbe_window_and_mass_range():
    prec = ion_mz(180.06339, "[M+H]+")
    v = vocabulary(GLUCOSE, prec, "[M+H]+")
    for k in range(len(v)):
        for h in (v.hmin[k], v.hmax[k]):
            assert dbe(v.counts[k], h) >= -0.5 and h >= 0
            assert 50.0 <= v.ion_mass(k, int(h)) < prec - 0.5


def test_unexplained_peak():
    v = vocabulary(GLUCOSE, ion_mz(180.06339, "[M+H]+"), "[M+H]+")
    a = annotate(v, [163.06010 + 0.4])
    assert a.n_alt[0] == 0 and len(a.word) == 0


def test_negative_mode():
    prec = ion_mz(180.06339, "[M-H]-")
    v = vocabulary(GLUCOSE, prec, "[M-H]-")
    # [M-H-H2O]- = C6H9O5-, 161.0455
    a = annotate(v, [161.04555])
    assert np.any(
        [word_label(v, int(k), int(h)) == "C6H9O5-" for k, h in zip(a.word, a.h, strict=True)]
    )
