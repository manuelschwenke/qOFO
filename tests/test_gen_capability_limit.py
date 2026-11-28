"""Plant excitation limiter (controller/gen_capability_limit.py, 2026-11-11).

Two-bus net: an external grid at 1.00 pu, a 100 MVA round-rotor machine at
90 MW behind 5 ohm.  At 1.05 pu its voltage demands about 125 Mvar, above the
stator limit sqrt(100^2 - 90^2) = 43.6 Mvar and above the static box of
+-50 Mvar; at 0.95 pu it absorbs beyond its under-excitation limit.
"""

import copy

import numpy as np
import pandapower as pp
import pytest

from controller.gen_capability_limit import (
    GenCapabilityLimit,
    install_gen_capability_limits,
)
from core.actuator_bounds import compute_generator_q_limits, generator_parameters_for_type


def _net(vm_gen: float) -> pp.pandapowerNet:
    net = pp.create_empty_network(sn_mva=100.0)
    b0 = pp.create_bus(net, vn_kv=110.0)
    b1 = pp.create_bus(net, vn_kv=110.0)
    pp.create_ext_grid(net, b0, vm_pu=1.0)
    pp.create_line_from_parameters(net, b0, b1, length_km=1.0, r_ohm_per_km=0.0,
                                   x_ohm_per_km=5.0, c_nf_per_km=0.0, max_i_ka=10.0)
    pp.create_gen(net, b1, p_mw=90.0, vm_pu=vm_gen, sn_mva=100.0, max_p_mw=100.0,
                  min_q_mvar=-50.0, max_q_mvar=50.0, name="G_test", type="Nuclear")
    pp.create_load(net, b1, p_mw=0.0, q_mvar=0.0)
    return net


def _solve(net):
    pp.runpp(net, run_control=True, enforce_q_lims=True, max_iteration=50)


def _curve(net, g=0):
    gp = generator_parameters_for_type("Nuclear", 100.0, 100.0)
    return compute_generator_q_limits(gp, float(net.res_gen.at[g, "p_mw"]),
                                      float(net.res_gen.at[g, "vm_pu"]))


def test_without_limiter_the_static_box_is_the_only_cap():
    net = _net(1.05)
    _solve(net)
    assert net.res_gen.at[0, "q_mvar"] == pytest.approx(50.0, abs=1e-6)


def test_oel_holds_q_on_the_stator_limit():
    net = _net(1.05)
    ctrl = install_gen_capability_limits(net)
    assert ctrl is not None and ctrl.gen_indices == [0]
    _solve(net)
    lo, hi = _curve(net)
    q = float(net.res_gen.at[0, "q_mvar"])
    assert hi == pytest.approx(np.sqrt(100.0 ** 2 - 90.0 ** 2), rel=1e-6)
    assert abs(q - hi) <= ctrl.tol
    # PQ at the limit: the terminal voltage falls below the set-point
    assert float(net.res_gen.at[0, "vm_pu"]) < 1.05 - 1e-3
    assert ctrl.held(net, [0]).tolist() == [1]


def test_uel_holds_q_on_the_under_excitation_limit():
    net = _net(0.95)
    ctrl = install_gen_capability_limits(net)
    _solve(net)
    lo, hi = _curve(net)
    q = float(net.res_gen.at[0, "q_mvar"])
    assert lo > -50.0                       # tighter than the static box
    assert abs(q - lo) <= ctrl.tol
    assert float(net.res_gen.at[0, "vm_pu"]) > 0.95 + 1e-3
    assert ctrl.held(net, [0]).tolist() == [-1]


def test_a_solve_inside_the_curve_is_unchanged():
    ref = _net(1.002)
    _solve(ref)
    net = _net(1.002)
    ctrl = install_gen_capability_limits(net)
    _solve(net)
    assert ctrl.n_resolves == 0
    assert ctrl.held(net, [0]).tolist() == [0]
    # Same power flow; the reference has no controller at all, so pandapower
    # takes another path through run_control (differences of 1e-15).
    np.testing.assert_allclose(net.res_bus.values, ref.res_bus.values, rtol=0, atol=1e-10)
    np.testing.assert_allclose(net.res_gen.values, ref.res_gen.values, rtol=0, atol=1e-10)


def test_limits_follow_the_operating_point_between_solves():
    net = _net(1.05)
    ctrl = install_gen_capability_limits(net)
    _solve(net)
    net.gen.at[0, "p_mw"] = 60.0            # more stator room at lower P
    _solve(net)
    lo, hi = _curve(net)
    assert hi == pytest.approx(np.sqrt(100.0 ** 2 - 60.0 ** 2), rel=1e-6)
    assert abs(float(net.res_gen.at[0, "q_mvar"]) - hi) <= ctrl.tol


def test_a_solve_without_q_limits_converges_and_leaves_q_free():
    # The runner's first post-contingency attempt runs without enforce_q_lims;
    # the limiter must accept it once its limits are current (2026-11-11:
    # Case 1 at the 250 Mvar connection hit ControllerNotConverged).
    net = _net(1.05)
    ctrl = install_gen_capability_limits(net)
    pp.runpp(net, run_control=True, enforce_q_lims=False, max_iteration=50)
    lo, hi = _curve(net)
    assert float(net.res_gen.at[0, "q_mvar"]) > hi + 10.0
    assert float(net.res_gen.at[0, "vm_pu"]) == pytest.approx(1.05)
    _solve(net)                             # then the clamped solve
    assert abs(float(net.res_gen.at[0, "q_mvar"]) - _curve(net)[1]) <= ctrl.tol


def test_reference_machine_and_init_units_are_excluded():
    net = _net(1.0)
    pp.create_gen(net, 0, p_mw=0.0, vm_pu=1.0, sn_mva=100.0, max_p_mw=100.0,
                  name="_TEMP_INIT", type="Nuclear")
    net.gen["slack"] = False
    g_slack = pp.create_gen(net, 0, p_mw=0.0, vm_pu=1.0, sn_mva=1000.0,
                            max_p_mw=1000.0, slack=True, name="G1", type="Equivalent")
    ctrl = install_gen_capability_limits(net)
    assert ctrl.gen_indices == [0]
    assert g_slack not in ctrl.gen_indices


def test_parameters_must_match_the_machines():
    net = _net(1.0)
    with pytest.raises(ValueError):
        GenCapabilityLimit(net, [0], [])
