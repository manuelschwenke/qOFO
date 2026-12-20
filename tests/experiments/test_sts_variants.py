"""STS variants of K3 (no request simulated): the variant registry; with the captured OPs present also
the guard on a real snapshot, the placements, the identity of the rebuilt reference controller and the
controller dimensions of the variants. (Kept from test_k3_swp.py when k3_swp.py was deleted, cleanup
Phase 1, 2026-12-20.)"""
from pathlib import Path

import numpy as np
import pytest

from experiments.ch_12_case3_sts_support import sts_variants as sv

OPS = Path(__file__).resolve().parents[2] / "results" / "ch_12_case3_sts_support" / \
    "0004_2026-11-11_165227_k3_ops_v5rb"

needs_ops = pytest.mark.skipif(not (OPS / "W6_DSO_2.pkl").exists(), reason="OP pickles absent")


def test_registry_shape():
    groups = {}
    for n, v in sv.VARIANTS.items():
        groups.setdefault(v["group"], []).append(n)
        for edit, _ in v["edits"]:
            assert edit in sv.EDITS and edit in sv.EDIT_FIELDS
    assert groups["reference"] == ["ref"]
    counts = {g: len(n) for g, n in groups.items()}
    assert counts == dict(reference=1, impedance=3, location=3, meshing=4, couplers=8,
                          transformer=2, capacity=4, technology=4, int_imp_loc=4, int_imp_q=4)
    assert sv.TAPS_FROZEN_SET == ("ref",) + tuple(groups["couplers"])
    assert sv.allowed_fields("Z2_near") == sv.EDIT_FIELDS["line_rx"] | sv.EDIT_FIELDS["ibg_bus"]
    assert sv.coupler_positions("cpl_02") == (0, 2) and sv.coupler_positions("Z2") == (0, 1, 2)


@needs_ops
def test_guard_placements_identity():
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    snap = sb.load_op(OPS / "W6_DSO_2.pkl")
    rep = sv.assert_controlled(snap)
    assert rep["ref"] == [] and rep["Q0.5"] == ["sgen.op_diagram"]
    net, hv = snap["net"], snap["hv"]
    disp = sv.placement(net, hv, "dispersed")
    assert sorted(disp.values()) == sorted(int(b) for b in hv.bus_indices)
    assert set(sv.placement(net, hv, "near").values()) == set(int(b) for b in
                                                              hv.coupling_hv_bus_indices)
    assert set(sv.placement(net, hv, "remote").values()) == {67, 68, 69}
    seed = int(snap["config"].measurement_noise.seed)
    ic = sv.identity_check(snap, noise_seed=seed)
    assert ic["problems"] == []
    assert ic["rel_h_isolated_vs_full_build"] < 1e-8


@needs_ops
def test_variant_controller_dimensions():
    from experiments.ch_12_case3_sts_support import sts_boundary as sb
    snap = sb.load_op(OPS / "W5_DSO_2.pkl")
    seed = int(snap["config"].measurement_noise.seed)
    ref_ctrl = sv.prepare(snap, "ref", noise_seed=seed)["controller"]
    ref = sv.weights_signature(ref_ctrl)
    lg = sv.loop_gain(ref_ctrl)
    assert np.isfinite(lg["lambda_all"]) and np.isfinite(lg["lambda_ibg"])
    assert sv.prepare(snap, "ref", noise_seed=seed)["loop_gain"]["kappa"] == 1.0
    for name, n_if, n_line, capped in (("cpl_02", 2, 11, True), ("radial_b", 3, 9, False)):
        v = sv.prepare(snap, name, noise_seed=seed)
        c = v["controller"].config
        g = v["loop_gain"]
        assert len(c.interface_trafo_indices) == n_if and len(c.current_line_indices) == n_line
        assert (g["kappa"] > 1.0) == capped
        assert g["lambda_ibg"] <= sv.lambda_cap() * (1 + 1e-9)
        assert sv.weights_signature(v["controller"], kappa=g["kappa"]) == ref
    q = sv.prepare(snap, "Q0.5", noise_seed=seed)["controller"].actuator_bounds
    r = sv.prepare(snap, "ref", noise_seed=seed)["controller"].actuator_bounds
    p = np.full(len(r.der_indices), 50.0)
    np.testing.assert_allclose(q.compute_der_q_bounds(p)[1], 0.5 * r.compute_der_q_bounds(p)[1])
