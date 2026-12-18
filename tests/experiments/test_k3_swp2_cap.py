"""K3-SWP2 Layer A on a toy net: device-bound and band-bound optima, the
acceptance power flow, the problem list."""
import numpy as np
import pandapower as pp
import pytest

from experiments.ch_12_case3_sts_support import k3_swp2_cap as ka

QMAX = float(np.sqrt(12.0 ** 2 - 6.0 ** 2))    # STATCOM envelope at P 6 of S_n 12


def _toy(band=(0.90, 1.10)):
    net = pp.create_empty_network()
    b0 = pp.create_bus(net, 110.0)
    b1 = pp.create_bus(net, 20.0)
    b2 = pp.create_bus(net, 10.0)
    b3 = pp.create_bus(net, 20.0)
    pp.create_ext_grid(net, b0, vm_pu=1.0, va_degree=0.0)
    pp.create_transformer3w(net, b0, b1, b2, std_type="63/25/38 MVA 110/20/10 kV")
    pp.create_line(net, b1, b3, length_km=2.0, std_type="NA2XS2Y 1x240 RM/25 12/20 kV")
    pp.create_load(net, b1, p_mw=2.0, q_mvar=0.5)
    pp.create_sgen(net, b3, p_mw=6.0, q_mvar=0.0, sn_mva=12.0)
    net.sgen["op_diagram"] = "STATCOM"
    pp.runpp(net, calculate_voltage_angles=True)
    sets = ka.Sets(ibg=[0], trafos=[0], ext=[0], v_buses=[b1, b3], lines=[0], band=band)
    sets.q_base = np.array([float(net.res_trafo3w.at[0, "q_hv_mvar"])])
    sets.p_base = np.array([float(net.res_trafo3w.at[0, "p_hv_mw"])])
    return net, sets


def test_problem_list():
    pb = ka.problems(3)
    assert len(pb) == 2 + 2 * 2 * 3
    assert pb[0] == dict(kind="E1", sign=1, j=None, cost=[-1, -1, -1])
    e2 = [p for p in pb if p["kind"] == "E2" and p["j"] == 1 and p["sign"] == -1][0]
    assert e2["cost"] == [0.0, 1.0, 0.0]


def test_envelope_matches_plant():
    net, sets = _toy()
    assert ka.envelope(net, sets)[0] == pytest.approx((-QMAX, QMAX))


def test_device_bound_range():
    net, sets = _toy()
    env = ka.envelope(net, sets)
    up = ka.solve(net, sets, env, cost=[-1.0])     # max import
    dn = ka.solve(net, sets, env, cost=[+1.0])     # max export
    for r in (up, dn):
        assert r["converged"] and r["accept"]["ok"], r.get("reason") or r["accept"]
    assert up["q_ibg"][0] == pytest.approx(-QMAX, abs=0.05)
    assert dn["q_ibg"][0] == pytest.approx(QMAX, abs=0.05)
    assert "ibg0:min" in up["binding"] and "ibg0:max" in dn["binding"]
    width = up["q_iface"][0] - dn["q_iface"][0]
    assert 2 * QMAX - 2.0 < width < 2 * QMAX + 2.0      # reactive losses only
    assert max(up["vm_ext"] + dn["vm_ext"]) == pytest.approx(1.0, abs=2e-6)   # boundary held


def test_band_bound_export():
    net, sets = _toy()
    v3 = float(net.res_bus.at[3, "vm_pu"])
    net_b, sets_b = _toy(band=(0.90, v3 + 0.002))
    env = ka.envelope(net_b, sets_b)
    dn = ka.solve(net_b, sets_b, env, cost=[+1.0])
    assert dn["converged"] and dn["accept"]["ok"]
    assert "bus3:vmax" in dn["binding"] and dn["q_ibg"][0] < QMAX - 1.0
    assert dn["accept"]["v_margin_min"] >= -ka.V_TOL_PU


def test_accept_rejects_band_violation():
    net, sets = _toy()
    v3 = float(net.res_bus.at[3, "vm_pu"])
    sets.band = (0.90, v3 + 0.002)
    r = ka.accept(net, sets, {0: QMAX}, [float(net.res_trafo3w.at[0, "q_hv_mvar"])])
    assert not r["ok"] and "band" in r["reason"]


def test_model_reproduces_pandapower_with_zip_loads():
    from experiments.ch_12_case3_sts_support import opf_rect as orc
    net, sets = _toy()
    net.load["const_i_p_percent"] = 60.0
    net.load["const_z_q_percent"] = 100.0
    net.sgen.at[0, "q_mvar"] = 4.0
    ka.base_state(net, sets)
    g = orc.grid_from_net(net, sets.ibg)
    chk = orc.check_model(net, g, sets.trafos, sets.lines)
    assert chk["balance_mva"] < 1e-6 and chk["iface_q_mvar"] < 1e-6
    assert chk["line_i_ka"] < 1e-6 and chk["winding_i_ka"] < 1e-6


def test_hold_keeps_interface():
    """With the only interface held, nothing can move: value ~ 0."""
    net, sets = _toy()
    env = ka.envelope(net, sets)
    r = ka.solve(net, sets, env, cost=[-1.0], hold={0: float(sets.q_base[0])})
    assert r["converged"] and r["accept"]["ok"]
    assert abs(r["q_iface"][0] - sets.q_base[0]) <= ka.HOLD_TOL_MVAR + 1e-6
