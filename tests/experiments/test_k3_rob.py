"""K3-ROB without simulation: loop-gain and mismatch algebra, row alignment, the closed-loop outcome
classifier, the case list and the selection of Layer B events from Layer A."""
import json

import numpy as np
import pytest

from experiments.ch_12_case3_sts_support import k3_rob as kr
from experiments.ch_12_case3_sts_support import swp2_variants as v2


def _b(seed=0, n_rows=5, n_der=4):
    rng = np.random.default_rng(seed)
    return dict(H=rng.normal(size=(n_rows, n_der)), gv=rng.uniform(0.5, 2.0, n_rows),
                gw=rng.uniform(1.0, 3.0, n_der), rows=[f"q{i}" for i in range(2)] + [f"v{i}" for i in range(n_rows - 2)],
                der=list(range(n_der)))


def test_gain_matched_is_lambda_max_of_b():
    b = _b()
    w = np.diag(np.sqrt(b["gv"]))
    big_b = w @ b["H"] @ np.diag(1.0 / b["gw"]) @ b["H"].T @ w      # eq:param:weights:recurrence
    assert kr.gain_matched(b) == pytest.approx(np.max(np.linalg.eigvalsh(big_b)), rel=1e-10)


def test_mismatch_matched_and_uniform_gain():
    b = _b(1)
    lam0 = kr.gain_matched(b)
    m = kr.mismatch(b, b["H"].copy())
    assert m["gamma_eff"] == pytest.approx(1.0)
    assert m["psi_s"] == pytest.approx(lam0)            # matched: the effective loop gain is lambda_max(B)
    assert m["dh_rel"] == 0.0
    assert m["rho_s"] == pytest.approx(max(abs(1 - lam0), abs(1 - min(e[0] for e in m["eig"] if abs(e[0]) > 1e-9))))
    g = 1.7
    mg = kr.mismatch(b, g * b["H"])
    assert mg["gamma_eff"] == pytest.approx(g)
    assert mg["lam_max_re"] == pytest.approx(g * lam0)
    assert mg["psi_s"] == pytest.approx(g * lam0)
    # the loop contracts while gamma * lambda0 < 2 (eq:param:weights:recurrence)
    scale = 1.9 / lam0
    assert kr.mismatch(dict(b, gw=b["gw"]), scale * b["H"])["class_s"] == "contracts" or scale * lam0 >= 2
    over = 2.2 / lam0
    assert kr.mismatch(b, over * b["H"])["class_s"] == "oscillatory"


def test_psi_complex_pair():
    # |1 - lambda| < 1  <=>  |lambda|^2 / Re lambda < 2 for a complex eigenvalue as well
    for lam in (0.5 + 0.9j, 1.2 + 0.7j, 0.3 + 0.8j):
        assert (abs(1 - lam) < 1) == (abs(lam) ** 2 / lam.real < 2)


def test_mismatch_sign_flip_is_no_descent():
    b = _b(2)
    ht = b["H"].copy()
    ht[:, 0] *= -3.0                       # one IBG acts the opposite way at the plant
    m = kr.mismatch(b, ht)
    assert m["lam_min_re"] < 0 and m["class_s"] == "no_descent"


def test_align_lost_interface_row():
    b0 = _b(3)
    bt = dict(b0, H=np.delete(b0["H"], 1, axis=0), rows=[r for r in b0["rows"] if r != "q1"])
    ht, miss = kr.align(b0, bt)
    assert miss == ["q1"]
    assert np.all(ht[1] == 0.0)
    assert np.array_equal(ht[0], b0["H"][0]) and np.array_equal(ht[2:], b0["H"][2:])
    with pytest.raises(ValueError):
        kr.align(b0, dict(bt, der=[9, 8, 7, 6]))


def _res(q_rows, q_set, taps=None):
    rows = []
    for k, q in enumerate(q_rows):
        rows.append(dict(time_s=20.0 * k, q_iface=list(q), vm_mon=[1.03, 1.04], taps=(taps or [0, 0, 0]),
                         line_loading=[40.0], trafo3w_loading=[50.0, 50.0, 50.0], status="optimal",
                         p_loss_mw=1.0, z_slack_max=0.0))
    return dict(rows=rows, q_set=list(q_set), q_base=list(q_set), v_set=[1.03, 1.03], v_band=(0.92, 1.08),
                caps=[], pf_fail=None, wall_s=1.0)


def test_classify_cycle_tracked_shortfall():
    n = 91
    q_set = [10.0, 20.0, 30.0]
    cyc = [[10.0, 20.0 + (2.0 if k % 2 else -2.0), 30.0] for k in range(n)]
    assert kr.classify(_res(cyc, q_set))["cls"] == "cycle"
    still = [[10.2, 20.1, 29.9]] * n
    c = kr.classify(_res(still, q_set))
    assert c["cls"] == "tracked" and c["e_end"] == pytest.approx(0.2)
    short = [[13.0, 20.0, 30.0]] * n
    assert kr.classify(_res(short, q_set))["cls"] == "shortfall"
    drift = [[10.0 + 0.8 * k, 20.0, 30.0] for k in range(n)]      # above the 0.5 Mvar settle tolerance
    assert kr.classify(_res(drift, q_set))["cls"] == "not_settled"
    pf = _res(still, q_set)
    pf["pf_fail"] = "LoadflowNotConverged"
    assert kr.classify(pf)["cls"] == "non_convergent"


def test_tap_positions():
    assert [kr.tap_position(r, 0, -13, 13) for r in kr.TAP_EVENTS] == [-13, -4, 4, 13]
    assert [kr.tap_position(r, -11, -13, 13) for r in kr.TAP_EVENTS] == [-13, -13, -7, 13]


def test_case_list():
    cases = kr.case_list(["W6", "W2"], ["tap1_max", "tap3_min"], 17)
    per_w = 1 + 11 * 3 + 3 * 2 + 2 + 3
    assert len(cases) == 2 * per_w
    assert len({kr._ckey(c) for c in cases}) == len(cases)
    assert not any(c["kind"] == "coupler" and c["mode"] == "S" for c in cases)
    t = [c for c in cases if c["event"] == "tap3_min"][0]
    assert t["transformer"] == 3 and t["rule"] == "min"
    assert sum(c["event"] == "tsl17" for c in cases) == 2


def test_select_from_layer_a(tmp_path):
    (tmp_path / "layer_a").mkdir()
    ev6 = [dict(event="tap1_max", kind="tap", status="done", psi_s=0.5),
           dict(event="tap2_min", kind="tap", status="done", psi_s=0.9),
           dict(event="tap3_p4", kind="tap", status="done", psi_s=0.2),
           dict(event="tsl12", kind="ts", status="done", psi_s=0.4),
           dict(event="tsl20", kind="ts", status="failed"),
           dict(event="G3out", kind="ts", status="done", psi_s=5.0)]
    ev2 = [dict(event="tap3_p4", kind="tap", status="done", psi_s=0.95),
           dict(event="tsl20", kind="ts", status="done", psi_s=0.6)]
    for w, ev in (("W6", ev6), ("W2", ev2)):
        (tmp_path / "layer_a" / f"{w}.json").write_text(json.dumps(dict(window=w, events=ev)), "utf-8")
    sel = kr.select_from_layer_a(tmp_path)
    assert sel["taps"] == ["tap3_p4", "tap2_min"]
    assert sel["ts_line"] == 20


def test_rob_registry():
    assert len(v2.ROB) == 11
    assert all(v2.ALL[n]["edits"][0][0] == "line_out" for n in v2.ROB)
    assert "line_out" in v2.EDITS and "line_out" in v2.EDIT_FIELDS
    assert set(kr.COUPLER_OUT.values()) <= set(v2.VARIANTS)
