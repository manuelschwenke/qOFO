"""Voltage rows in the joint box / C+I programme (2026-11-21)."""
import itertools

import numpy as np

from controller.joint_cair import common_individual_set, joint_capability_box

# Two interfaces, two units (the Ch. 5 example), one observed bus.
S = np.array([[0.75, 0.25], [0.25, 0.75]])
DN, UP = np.array([-10.0, -10.0]), np.array([10.0, 10.0])
HV = np.array([[1e-3, 1e-3]])          # 1 mpu per Mvar at the bus


def _corners_ok(qmin, qmax, vrows, tol=1e-3):
    """Every box corner is realisable inside the headroom and the voltage rows."""
    import cvxpy as cp
    Hv, lo, hi = vrows
    for bits in itertools.product((0, 1), repeat=2):
        tgt = np.where(np.array(bits) == 1, qmax, qmin)
        x = cp.Variable(2)
        p = cp.Problem(cp.Minimize(0), [S @ x == tgt, x >= DN - tol, x <= UP + tol,
                                        Hv @ x >= lo - tol, Hv @ x <= hi + tol])
        p.solve(solver=cp.CLARABEL)
        if p.status != "optimal":
            return False
    return True


def test_loose_band_changes_nothing():
    v = (HV, np.array([-0.1]), np.array([0.1]))
    a = joint_capability_box(S, DN, UP)
    b = joint_capability_box(S, DN, UP, vrows=v)
    assert np.allclose(a[0], b[0], atol=1e-3) and np.allclose(a[1], b[1], atol=1e-3)
    assert b[2]["v_active"] == 0


def test_tight_upper_band_cuts_the_raising_side():
    v = (HV, np.array([-0.1]), np.array([0.004]))        # 4 mpu up, 100 mpu down
    a = joint_capability_box(S, DN, UP)
    b = joint_capability_box(S, DN, UP, vrows=v)
    assert np.all(b[1] < a[1] - 0.5)                      # upper limits shrink
    # The lower limits do not shrink; the log objective may even widen them,
    # because the mixed corners leave room once the upper limits are smaller.
    assert np.all(b[0] <= a[0] + 1e-3)
    assert b[2]["v_active"] > 0
    assert _corners_ok(b[0], b[1], v)


def test_ci_with_voltage_rows_feasible_and_tighter():
    v = (HV, np.array([-0.1]), np.array([0.004]))
    a = common_individual_set(S, DN, UP)
    b = common_individual_set(S, DN, UP, vrows=v)
    assert b[3]["status"] == "optimal"
    assert b[3]["c_hi"] < a[3]["c_hi"] - 0.5
    assert b[3]["v_active"] > 0


def test_bus_outside_band_keeps_programme_feasible():
    v = (HV, np.array([0.01]), np.array([0.02]))          # both margins wrong-signed: clipped to 0
    b = joint_capability_box(S, DN, UP, vrows=v)
    assert b[0] is not None
