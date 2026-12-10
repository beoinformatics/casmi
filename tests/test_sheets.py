"""Answer sheets (casmi.sheets): pieces, containment cells, caps."""

import numpy as np

from casmi.sheets import SheetConfig, cells, sheet_from_smiles


def test_glucoside_sheet_has_sugar_loss_cells():
    s = sheet_from_smiles("OC[C@H]1OC(Oc2ccccc2)[C@H](O)[C@@H](O)[C@@H]1O")  # phenyl glucoside
    assert s.pieces[0] == "C12O6" and s.depth[0] == 0
    assert "C6O5" in s.pieces and "C6O1" in s.pieces  # hexose and phenol pieces
    c = cells(s)
    assert ("C12O6", "C6O1") in c  # whole -> phenol by one cut (sugar lost)
    assert ("C12O6", "C6O5") in c  # whole -> hexose piece
    assert all(int(s.depth[i]) == int(s.depth[j]) - 1 for i, j in s.pairs)


def test_caps_and_min_piece():
    cfg = SheetConfig(max_pieces=20, max_pairs=30, min_heavy=3)
    s = sheet_from_smiles("CC(=O)Oc1ccccc1C(=O)O", cfg)
    assert len(s.pieces) <= 20 and len(s.pairs) <= 30
    counts = s.counts.sum(1)
    assert (counts[1:] >= 3).all()
    assert np.all(s.mass[1:] >= cfg.min_mass)


def test_isomers_differ():
    a = sheet_from_smiles("COc1ccc(O)cc1")  # 4-methoxyphenol
    b = sheet_from_smiles("OCc1ccc(O)cc1")  # 4-hydroxybenzyl alcohol
    assert a.pieces[0] == b.pieces[0] == "C7O2"
    assert cells(a) != cells(b)
