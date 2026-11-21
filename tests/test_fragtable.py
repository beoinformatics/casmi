import numpy as np

from casmi.formula import M_H, M_PROTON
from casmi.fragtable import identities, key_hash, observe
from casmi.physics import D13C, KS, frag_table

SMILES = "COc1ccc(CC(=O)OC2CCCCC2N)cc1"
PREC = 264.16


def _setup():
    t = frag_table(SMILES)
    ident = identities(t)
    names, lid = np.unique(ident, return_inverse=True)
    return t, names, lid


def _contenders(t, lid, p, tol=0.003):
    ions = t.mass[:, None] + M_PROTON + KS[None, :] * M_H
    return {int(i) for i in lid[(np.abs(ions - p) <= tol).any(1)]}


def test_identity_marks_cut_atoms_and_hash_is_stable():
    t, names, _ = _setup()
    assert "[CH3][O]" in names  # methoxy piece: the oxygen lost its ring neighbour
    assert "[CH3]" in names
    assert key_hash("+", 1, "[CH3][O]") == key_hash("+", 1, "[CH3][O]")
    assert key_hash("+", 1, "[CH3][O]") != key_hash("+", 2, "[CH3][O]")
    assert key_hash("-", 1, "[CH3][O]") < 2**63


def test_clean_peak_counts_one_identity_others_unobserved():
    t, names, lid = _setup()
    ions = t.mass + M_PROTON  # k = 0
    for f in np.flatnonzero((ions > 60) & (ions < PREC - 1)):
        if len(_contenders(t, lid, ions[f])) == 1:
            break
    ob = observe(t.mass, lid, np.ones(len(t.mass)), [ions[f]], [1.0], 1.0, PREC)
    row = int(np.flatnonzero(ob.ids == lid[f])[0])
    assert ob.status[row] == 1 and ob.k_clean[row, 3] == 1 and ob.int_clean[row] == 1.0
    assert (np.delete(ob.status, row) == 0).all()
    assert not ob.shared and ob.k_shared.sum() == 0
    assert np.isclose(ob.w_share.sum(), 1.0)


def test_shared_peak_credits_nobody_and_is_recorded():
    t, names, lid = _setup()
    ions = t.mass + M_PROTON
    pick = None
    for f in np.flatnonzero((ions > 60) & (ions < PREC - 1)):
        c = _contenders(t, lid, ions[f])
        if len(c) > 1:
            pick = (ions[f], c)
            break
    assert pick is not None
    p, cont = pick
    ob = observe(t.mass, lid, np.ones(len(t.mass)), [p], [1.0], 1.0, PREC)
    assert ob.k_clean.sum() == 0 and ob.int_clean.sum() == 0
    assert {int(i) for i in ob.ids[ob.status == 2]} == cont
    assert {s[2] for s in ob.shared} == cont
    assert (ob.status[~np.isin(ob.ids, list(cont))] == 0).all()


def test_isotope_suspect_peak_is_not_a_positive():
    t, names, lid = _setup()
    ions = t.mass + M_PROTON
    f = int(np.flatnonzero((ions > 80) & (ions < PREC - 3))[0])
    # a weak peak one 13C above a strong one: whatever matches it must not be counted
    ob = observe(
        t.mass, lid, np.ones(len(t.mass)), [ions[f], ions[f] + D13C], [1.0, 0.1], 1.0, PREC
    )
    only = observe(t.mass, lid, np.ones(len(t.mass)), [ions[f]], [1.0], 1.0, PREC)
    assert (ob.k_clean == only.k_clean).all() and (ob.k_shared == only.k_shared).all()
    assert set(ob.status[ob.status != only.status]) <= {3}


def test_out_of_range_and_empty():
    t, names, lid = _setup()
    assert observe(t.mass, lid, np.ones(len(t.mass)), [], [], 1.0, PREC) is None
    assert observe(t.mass, lid, np.ones(len(t.mass)), [PREC], [1.0], 1.0, PREC) is None


def test_context_keys_loss_and_site():
    from casmi.fragtable import LOSS_MAX, context_keys

    t, names, lid = _setup()
    loss, site, n_loss = context_keys(t)
    ident = identities(t)
    assert len(loss) == len(site) == len(ident)
    i = ident.index("[CH3][O]")  # methoxy piece: the complement is everything else (large)
    assert n_loss[i] > LOSS_MAX and loss[i] == ""
    assert site[i] == ["[CH3][1O]"]  # one cut atom, marked
    j = loss.index("[CH3][O]")  # the big piece that lost the methoxy
    assert len(site[j]) == 1 and "[1c]" in site[j][0]
    two = [s for s, d in zip(site, t.depth, strict=True) if d == 2]
    assert max(len(s) for s in two) >= 2  # two-cut pieces have a site per cut atom
    assert all("1" in x for s in site for x in s)


def test_clean_cluster_reads_all_shifts_of_the_piece():
    from casmi.fragtable import clean_clusters, piece_formula

    t, names, lid = _setup()
    ions = t.mass + M_PROTON
    for f in np.flatnonzero((ions > 80) & (ions < PREC - 5)):
        if len(_contenders(t, lid, ions[f])) == 1 and len(_contenders(t, lid, ions[f] - M_H)) <= 1:
            break
    mz = [ions[f] - M_H, ions[f], ions[f] + 5 * M_H]
    cl = clean_clusters(t.mass, lid, mz, [0.5, 1.0, 0.25], 1.0, PREC)
    c = next(c for c in cl if c.lid == lid[f])
    assert c.k == 0
    assert np.isclose(c.v[3], 1.0 / 1.75) and np.isclose(c.v[2], 0.5 / 1.75)
    assert c.v[[0, 1, 4, 5, 6]].sum() == 0 and c.rel == 1.0
    assert piece_formula(t.mol, t.fr.atoms[t.keep[f]]).startswith("C")
    assert piece_formula(t.mol, [0]) == "CH3"  # methoxy carbon


def test_identity_survives_cut_through_stereo_double_bond():
    t = frag_table("C/C=C/c1ccccc1OC")  # trans-propenyl: cuts next to the stereo double bond
    ident = identities(t)
    assert len(ident) == len(t.keep) and all(ident)
    assert not any("/" in s or "\\\\" in s for s in ident)


def _corr_table(tmp_path, entries, a=1.0):
    """A tiny fragcorr table: entries = {key hash: (O, E)}."""
    import json

    keys = np.array(sorted(entries), np.int64)
    np.save(tmp_path / "keys.npy", keys)
    np.save(tmp_path / "o_any.npy", np.array([entries[k][0] for k in keys], np.float32))
    np.save(tmp_path / "e_any.npy", np.array([entries[k][1] for k in keys], np.float32))
    lv = {f"{k}|{p}|{d}": a for k in ("ident", "loss", "site") for p in "+-" for d in (1, 2)}
    (tmp_path / "params.json").write_text(json.dumps({"a": {"any": lv}}))
    return str(tmp_path)


def test_fragment_correction_shrinks_from_global_to_specific(tmp_path):
    from casmi.fragcorr import FragmentCorrection

    t = frag_table(SMILES)
    ident = identities(t)
    i = ident.index("[CH3][O]")
    depth = int(t.depth[i])
    k_id = key_hash("+", depth, "[CH3][O]")
    few = FragmentCorrection(_corr_table(tmp_path, {k_id: (0.0, 0.1)}))
    c = few.factors(t, SMILES, True)
    assert np.isclose(c[i], 1.0 / 1.1)  # little data: stays near the global weight (1)
    others = [r for r, s in enumerate(ident) if s != "[CH3][O]"]
    assert np.allclose(c[others], 1.0)  # no data: exactly the global weight
    (tmp_path / "b").mkdir()
    many = FragmentCorrection(_corr_table(tmp_path / "b", {k_id: (300.0, 100.0)}))
    assert np.isclose(many.factors(t, SMILES, True)[i], 301.0 / 101.0)  # data: about O / E
    assert np.allclose(many.factors(t, SMILES, False), 1.0)  # other polarity: no data
