"""K3-SWP design (no request simulated): variant registry, guard, directions,
amplitudes, task counts; with the captured OPs present also the guard on a real
snapshot, the placements and the identity of the rebuilt reference controller."""
from pathlib import Path

import numpy as np
import pytest

from experiments.ch_12_case3_sts_support import k3_swp as ks
from experiments.ch_12_case3_sts_support import sts_variants as sv

OPS = Path(__file__).resolve().parents[2] / "results" / "ch_12_case3_sts_support" / \
    "0004_2026-11-11_165227_k3_ops_v5rb"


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


def test_directions():
    d3 = ks.directions_for((0, 1, 2))
    assert len(d3) == 10 and d3["pair12"] == [0.0, 1.0, -1.0] and d3["pair21"] == [0.0, -1.0, 1.0]
    d2 = ks.directions_for((0, 2))
    assert sorted(d2) == sorted(["common+", "common-", "single0+", "single0-", "single2+",
                                 "single2-", "pair02", "pair20"])
    assert d2["single2+"] == [0.0, 1.0]
    assert ks.directions_for((1,)) == {"common+": [1.0], "common-": [-1.0]}


def test_amplitudes():
    assert ks.amplitudes(0.5) == ("absolute_fallback", [5.0, 10.0, 25.0, 50.0])
    assert ks.amplitudes(20.0) == ("abs+joint", [15.0, 20.0, 25.0, 30.0])
    assert ks.amplitudes(25.0)[1] == [18.75, 25.0, 37.5]         # 1 x joint = 25 merged
    big = ks.amplitudes(348.4)[1]                                 # one coupler, W6
    assert big[0] == 25.0 and big[-3:] == [261.3, 348.4, 522.6] and len(big) == 7
    assert max(b / a for a, b in zip(big, big[1:])) <= 2.0 + 1e-9


def _fake_settles():
    out = []
    for n in sv.VARIANTS:
        pos = list(sv.coupler_positions(n))
        k = len(pos)
        # two IBGs per interface, S = identity blocks: joint edge 30 in every direction
        S = np.kron(np.eye(k), np.ones((1, 2))) * 0.5
        ing = dict(S=S.tolist(), q0=[0.0] * 2 * k, qmin=[-60.0] * 2 * k, qmax=[60.0] * 2 * k)
        for w in ks.WINDOWS:
            out.append(dict(status="settled", variant=n, group=sv.VARIANTS[n]["group"], op=w,
                            seed_k=1, positions=pos, cair_dmin=[-60.0] * k,
                            cair_dmax=[60.0] * k, cair_ingredients=ing))
    return out


def test_task_counts():
    tasks = ks.battery_tasks(_fake_settles())
    keys = {ks._bkey(t) for t in tasks}
    assert len(keys) == len(tasks)
    t1 = next(t for t in tasks if t["variant"] == "ref" and t["direction"] == "common+")
    assert t1["joint_edge"] == pytest.approx(60.0) and t1["edge"] == pytest.approx(60.0)
    assert sorted(t["eta"] for t in tasks if t["variant"] == "ref" and t["op"] == "W6"
                  and t["taps"] == "enabled" and t["direction"] == "common+") == [25.0, 45.0,
                                                                                  60.0, 90.0]
    n3 = sum(1 for n in sv.VARIANTS if len(sv.coupler_positions(n)) == 3)
    n2 = sum(1 for n in sv.VARIANTS if len(sv.coupler_positions(n)) == 2)
    n1 = sum(1 for n in sv.VARIANTS if len(sv.coupler_positions(n)) == 1)
    assert (n3, n2, n1) == (29, 4, 4)
    per = {3: 1 + 10 * 4, 2: 1 + 8 * 4, 1: 1 + 2 * 4}
    enabled = 3 * (n3 * per[3] + n2 * per[2] + n1 * per[1])
    frozen = 3 * (per[3] + n2 * per[2] + n1 * per[1])
    assert len(tasks) == enabled + frozen == 4071 + 627
    assert len(ks.settle_tasks({w: dict(path="x") for w in ks.WINDOWS}, list(sv.VARIANTS),
                               ks.WINDOWS)) == 111


def test_edges_total_q_against_ref(tmp_path):
    """One coupler delivering 60 Mvar against ref's 30 Mvar on each of three:
    2x per binding coupler, 60/90 in total Q over the requested couplers."""
    import json
    settles = {(s["variant"], s["op"]): s for s in _fake_settles()}
    (tmp_path / "settle").mkdir()
    (tmp_path / "runs").mkdir()
    recs = []
    for v, r, dq in (("ref", [1.0, 1.0, 1.0], [30.0, 31.0, 30.0]), ("cpl_1", [1.0], [60.0])):
        s = settles[(v, "W6")]
        (tmp_path / "settle" / f"{v}__W6.json").write_text(json.dumps(s), "utf-8")
        base = dict(variant=v, group=s["group"], op="W6", taps="enabled", grid="abs+joint",
                    edge=60.0)
        recs.append(dict(base, direction="zero", eta=0.0, r=[0.0] * len(r),
                         metrics=dict(outcome="tracked_admissible", f_v=0.010)))
        recs.append(dict(base, direction="common+", eta=60.0, r=r,
                         metrics=dict(outcome="shortfall_admissible", f_v=0.012, dq_del=dq)))
    for d in recs:
        (tmp_path / "runs" / f"{ks._bkey(d)}.json").write_text(json.dumps(d), "utf-8")
    e = {x["variant"]: x for x in ks.tables(tmp_path)["edges"]}
    assert e["ref"]["delivered_adm"] == pytest.approx(30.0) and e["ref"]["n_active"] == 3
    assert e["ref"]["delivered_total_adm"] == pytest.approx(90.0)
    assert e["cpl_1"]["delivered_over_ref"] == pytest.approx(2.0)
    assert e["cpl_1"]["total_over_ref"] == pytest.approx(60.0 / 90.0)
    assert e["ref"]["total_over_ref"] == pytest.approx(1.0)


def test_failed_settle_gets_no_battery():
    s = _fake_settles()[:1]
    s[0]["status"] = "prepare_failed"
    assert ks.battery_tasks(s) == []


needs_ops = pytest.mark.skipif(not (OPS / "W6_DSO_2.pkl").exists(), reason="OP pickles absent")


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
