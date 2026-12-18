"""K3-SWP2 variants: registry, split rule, and (with the captured OPs present)
zones, the guard and the zone-based placements on the W6 snapshot."""
from pathlib import Path

import pytest

from experiments.ch_12_case3_sts_support import swp2_variants as v2

OPS = Path(__file__).resolve().parents[2] / "results" / "ch_12_case3_sts_support" / \
    "0004_2026-11-11_165227_k3_ops_v5rb"


def test_registry():
    groups = {}
    for n, v in v2.VARIANTS.items():
        groups.setdefault(v["group"], []).append(n)
        for e, _ in v["edits"]:
            assert e in v2.EDITS and e in v2.EDIT_FIELDS
    assert {g: len(n) for g, n in groups.items()} == dict(
        reference=1, F1_qrange=3, F2_impedance=4, F3_split=4, F4_couplers=8, F5_distance=2, I1_imp_q=4)
    assert len(v2.GRID) == 35 and not v2.GRID["G_z1.00_q1.00"]["edits"]


def test_split_balanced_and_concentrated():
    sn = {1: 100.0, 2: 70.0, 3: 30.0, 4: 70.0, 5: 30.0, 6: 100.0}   # total 400
    zone0 = {1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 0}
    a = v2.split_assignment(sn, zone0, 3, "balanced")
    sums = [sum(sn[s] for s in sn if a[s] == z) for z in range(3)]
    assert max(sums) - min(sums) <= 40.0 + 1e-9
    assert a[6] == 0                                   # fewest moves: unit 6 stays
    assert set(v2.split_assignment(sn, zone0, 3, "concentrated").values()) == {1}


needs_ops = pytest.mark.skipif(not (OPS / "W6_DSO_2.pkl").exists(), reason="OP pickles absent")


@needs_ops
def test_zones_guard_and_placements():
    from experiments.ch_12_case3_sts_support.sts_boundary import load_op
    snap = load_op(OPS / "W6_DSO_2.pkl")
    z = v2.zones(snap)
    cpl = [int(b) for b in snap["hv"].coupling_hv_bus_indices]
    assert [z[b] for b in cpl] == [0, 1, 2]            # each coupler bus is in its own zone
    changed = v2.guard(snap, z)
    assert changed["ref"] == [] and "sgen.bus" in changed["split_bal"]
    for n, fields in changed.items():
        assert set(fields) <= {f"{t}.{c}" for t, c in v2.allowed_fields(n)}
    near = v2.apply(snap, "dist_near", z)
    for s in snap["hv"].sgen_indices:
        b = int(near["net"].sgen.at[int(s), "bus"])
        assert b in cpl
        assert z[int(snap["net"].sgen.at[int(s), "bus"])] == cpl.index(b)   # zone kept
    conc = v2.apply(snap, "split_conc", z)
    assert {z[int(conc["net"].sgen.at[int(s), "bus"])] for s in snap["hv"].sgen_indices} == {1}
    # no IBG shares a bus with a voltage-dependent load (pandapower would scale its P by |V|)
    from experiments.ch_12_case3_sts_support import k3_swp2_cap as ka, opf_rect as orc
    net, sets, _ = ka.layer_a_net(conc)
    chk = orc.check_model(net, orc.grid_from_net(net, sets.ibg), sets.trafos, sets.lines)
    assert chk["balance_mva"] < 1e-3, chk
    four = v2.apply(snap, "T1234_U", z)
    net4, sets4, _ = ka.layer_a_net(four)
    assert len(sets4.trafos) == 4 and int(net4.trafo3w.at[sets4.trafos[3], "mv_bus"]) == 68
    chk4 = orc.check_model(net4, orc.grid_from_net(net4, sets4.ibg), sets4.trafos, sets4.lines)
    assert chk4["balance_mva"] < 1e-3, chk4
    assert ka._positions(snap["hv"].coupling_trafo_indices, sets4.trafos) == [0, 1, 2, 3]
