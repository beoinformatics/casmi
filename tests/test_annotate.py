import numpy as np

from casmi import annotate, chem
from casmi.formula import M_PROTON


def test_protonated_fragment_and_loss():
    # caffeine C8H10N4O2, [M+H]+; fragment C6H7N3O (loss of C2H3NO, methyl isocyanate)
    pmz = chem.ion_mz(chem.formula_mass("C8H10N4O2"), "[M+H]+")
    frag = chem.formula_mass("C6H7N3O") + M_PROTON
    a = annotate.annotate("C8H10N4O2", [frag, 50.1234], pmz, "[M+H]+")
    el = list(annotate.ELEMENTS)
    assert a.ok.tolist() == [True, False]
    c = dict(zip(el, a.counts[0].tolist(), strict=True))
    assert (c["C"], c["H"], c["N"], c["O"]) == (6, 7, 3, 1)
    loss = dict(zip(el, a.loss[0].tolist(), strict=True))
    assert (loss["C"], loss["H"], loss["N"], loss["O"]) == (2, 3, 1, 1)
    assert abs(a.ppm[0]) < 1.0
    assert a.ion[1] == -1


def test_peaks_at_precursor_skipped():
    pmz = chem.ion_mz(chem.formula_mass("C8H10N4O2"), "[M+H]+")
    a = annotate.annotate("C8H10N4O2", np.array([pmz]), pmz, "[M+H]+")
    assert not a.ok.any()
