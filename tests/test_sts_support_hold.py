"""
Tests for the STS supply hold and the parent's interface hand-over
==================================================================

``sts_support_hold_mpu`` (2026-11-20): after a sudden dip of the TS-side
coupler-bus voltage, the STS-OFO gets one extra soft MIQP row that keeps the
predicted SUM of its interface flows from rising (load convention: no
withdrawal of supply) until the parent's next set-point.  ``tso_pcc_rebase``
re-bases the parent's interface inputs on the realised flow (measured flow
minus the TSO-bank feedforward).  Both are off by default.

Author: Manuel Schwenke / Claude Code (2026-11-20)
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

import controller.base_controller as base_mod
from configs.config import MultiTSOConfig
from experiments.runners._multi_tso_helpers import rebase_pcc_inputs
from tests.test_sts_coupler_hold import dso  # noqa: F401  (fixture)


# ── configuration ────────────────────────────────────────────────────────────

def test_defaults_are_off():
    cfg = MultiTSOConfig()
    assert cfg.sts_support_hold_mpu == 0.0
    assert cfg.tso_pcc_rebase == "off"
    assert cfg.sts_support_hold_g_z > 0.0
    assert cfg.sts_iface_droop_mvar_per_pu == 0.0


@pytest.mark.parametrize("fields", [
    {"sts_support_hold_mpu": 20.0},
    {"sts_support_hold_mpu": 20.0, "tso_pcc_rebase": "after_hold"},
    {"tso_pcc_rebase": "always"},
    {"sts_iface_droop_mvar_per_pu": 2000.0, "tso_pcc_rebase": "always"},
    {"sts_iface_droop_mvar_per_pu": 2000.0, "tso_pcc_rebase": "droop"},
    {"sts_iface_droop_mvar_per_pu": 2000.0, "sts_iface_droop_scale": "rating",
     "sts_iface_droop_deadband_pu": 0.01},
])
def test_valid_settings_accepted(fields):
    dataclasses.replace(MultiTSOConfig(), **fields).validate_integrator_mode()


@pytest.mark.parametrize("fields, match", [
    ({"sts_support_hold_mpu": -1.0}, "sts_support_hold_mpu"),
    ({"sts_support_hold_g_z": 0.0}, "sts_support_hold_g_z"),
    ({"tso_pcc_rebase": "sometimes"}, "tso_pcc_rebase"),
    ({"tso_pcc_rebase": "after_hold"}, "needs sts_support_hold_mpu"),
    ({"sts_iface_droop_mvar_per_pu": -5.0}, "sts_iface_droop_mvar_per_pu"),
    ({"tso_pcc_rebase": "droop"}, "needs sts_iface_droop_mvar_per_pu"),
    ({"sts_iface_droop_scale": "capacity"}, "sts_iface_droop_scale"),
    ({"sts_iface_droop_deadband_pu": -0.01}, "sts_iface_droop_deadband_pu"),
])
def test_invalid_settings_rejected(fields, match):
    cfg = dataclasses.replace(MultiTSOConfig(), shunt_dispatch="off", **fields)
    with pytest.raises(ValueError, match=match):
        cfg.validate_integrator_mode()


# ── the extra MIQP row of the STS controller ────────────────────────────────

def test_no_row_when_inactive(dso):
    controller, measurement = dso
    controller.initialise(measurement)
    H = np.ones((3, controller.n_controls))
    assert controller._extra_output_rows(measurement, H, np.zeros(3)) is None


def test_row_is_sum_of_interface_rows(dso):
    controller, measurement = dso
    controller.initialise(measurement)
    n_if = len(controller.config.interface_trafo_indices)
    H = np.arange(6 * controller.n_controls, dtype=float).reshape(6, -1)
    y = np.array([-40.0, 1.0, 1.0, 1.0, 0.1, 0.1])
    controller.set_supply_hold(True, g_z=123.0)
    h, y_x, lo, hi, gz = controller._extra_output_rows(measurement, H, y)
    np.testing.assert_allclose(h[0], H[:n_if].sum(axis=0))
    assert y_x[0] == pytest.approx(y[:n_if].sum())
    assert hi[0] == pytest.approx(y[:n_if].sum())     # no rise of the sum
    assert lo[0] < -1e6                                # no lower limit
    assert gz[0] == pytest.approx(123.0)
    controller.set_supply_hold(False)
    assert controller._extra_output_rows(measurement, H, y) is None


def test_invalid_g_z_rejected(dso):
    controller, _ = dso
    with pytest.raises(ValueError, match="g_z"):
        controller.set_supply_hold(True, g_z=0.0)


@pytest.fixture
def build_log(monkeypatch):
    """Record the output dimension every ``step()`` hands to the builder."""
    log = []
    real = base_mod.build_miqp_problem

    def spy(*args, **kwargs):
        log.append(len(kwargs["y_current"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(base_mod, "build_miqp_problem", spy)
    return log


def _predicted_interface_change(controller, measurement):
    y0 = controller._extract_outputs(measurement)
    out = controller.step(measurement)
    n_if = len(controller.config.interface_trafo_indices)
    return float(np.sum(out.y_predicted[:n_if] - y0[:n_if])), out


def test_hold_blocks_the_withdrawal(dso, build_log):
    """Tracking error q - Q_set < 0 (supply above the set-point): without the
    hold the step raises the interface flow; with it the predicted sum does
    not rise, and the builder sees one extra row."""
    controller, measurement = dso
    controller.initialise(measurement)
    n_if = len(controller.config.interface_trafo_indices)
    q_meas = np.asarray(measurement.interface_q_hv_side_mvar[:n_if], float)
    controller.q_setpoint_mvar = q_meas + 50.0
    d_free, out_free = _predicted_interface_change(controller, measurement)
    if d_free <= 1e-6:
        pytest.skip("mock H gives no withdrawal to block")
    n_rows_free = build_log[-1]

    # A very stiff row: the predicted sum practically does not rise.
    controller.reset()
    controller.initialise(measurement)
    controller.q_setpoint_mvar = q_meas + 50.0
    controller.set_supply_hold(True, g_z=1e8)
    d_hold, out_hold = _predicted_interface_change(controller, measurement)
    assert build_log[-1] == n_rows_free + 1
    assert d_hold <= 1e-3 * d_free + 1e-6
    # the controller's own outputs keep their layout
    assert np.size(out_hold.y_predicted) == np.size(out_free.y_predicted)
    assert np.size(out_hold.z_slack) == np.size(out_free.z_slack)
    assert np.size(controller._last_extra_slack) == 1

    # The design weight: the remaining rise is the slack at which the row's
    # marginal cost 2 g_z z balances the tracking incentive 2 g_q |e| per
    # Mvar, i.e. z = g_q |e| / g_z (here 1 * 50 / 1e4 = 5e-3 Mvar).
    controller.reset()
    controller.initialise(measurement)
    controller.q_setpoint_mvar = q_meas + 50.0
    controller.set_supply_hold(True, g_z=1e4)
    d_soft, _ = _predicted_interface_change(controller, measurement)
    z_expected = float(controller.config.g_q) * 50.0 / 1e4
    assert d_soft == pytest.approx(z_expected, rel=0.1)
    assert d_soft < 0.1 * d_free


def test_inactive_hold_leaves_the_step_unchanged(dso):
    controller, measurement = dso
    controller.initialise(measurement)
    q_set = controller.q_setpoint_mvar.copy() + 30.0
    controller.q_setpoint_mvar = q_set.copy()
    out_a = controller.step(measurement)
    controller.reset()
    controller.initialise(measurement)
    controller.q_setpoint_mvar = q_set.copy()
    controller.set_supply_hold(False)
    out_b = controller.step(measurement)
    np.testing.assert_array_equal(out_a.u_new, out_b.u_new)


# ── hand-over of the parent's interface inputs ──────────────────────────────

def _fake_tso(u, pcc, n_der=2):
    cfg = SimpleNamespace(pcc_trafo_indices=pcc, der_mapping=None,
                          der_indices=list(range(n_der)))
    return SimpleNamespace(_u_current=np.asarray(u, dtype=float), config=cfg)


def _fake_meas(itf, q):
    return SimpleNamespace(interface_transformer_indices=np.asarray(itf),
                           interface_q_hv_side_mvar=np.asarray(q, dtype=float))


def test_rebase_selected_couplers_net_of_offset():
    # u = [DER, DER | pcc 10, 11, 12 | gen]
    ctrl = _fake_tso([1.0, 2.0, -50.0, -20.0, -5.0, 1.03], pcc=[10, 11, 12])
    meas = _fake_meas([12, 10, 11], [-7.0, -80.0, -60.0])   # other order
    shifts = rebase_pcc_inputs(ctrl, meas, [10, 11], {10: -4.0})
    np.testing.assert_allclose(ctrl._u_current,
                               [1.0, 2.0, -76.0, -60.0, -5.0, 1.03])
    assert shifts == {10: pytest.approx(-26.0), 11: pytest.approx(-40.0)}


def test_rebase_all_and_missing_coupler():
    ctrl = _fake_tso([0.0, 0.0, -50.0, -20.0], pcc=[10, 11])
    meas = _fake_meas([10], [-80.0])                         # 11 not measured
    shifts = rebase_pcc_inputs(ctrl, meas, None, {})
    np.testing.assert_allclose(ctrl._u_current, [0.0, 0.0, -80.0, -20.0])
    assert set(shifts) == {10}


def test_rebase_noops():
    ctrl = _fake_tso([0.0, 0.0, -50.0], pcc=[10])
    meas = _fake_meas([10], [-80.0])
    assert rebase_pcc_inputs(ctrl, meas, [99], {}) == {}
    assert rebase_pcc_inputs(ctrl, meas, [], {}) == {}
    ctrl._u_current = None
    assert rebase_pcc_inputs(ctrl, meas, None, {}) == {}


def test_shift_adds_droop_share_and_keeps_command():
    from experiments.runners._multi_tso_helpers import shift_pcc_inputs
    ctrl = _fake_tso([0.0, 0.0, -50.0, -20.0], pcc=[10, 11])
    out = shift_pcc_inputs(ctrl, {11: -7.5, 99: 3.0})
    np.testing.assert_allclose(ctrl._u_current, [0.0, 0.0, -50.0, -27.5])
    assert out == {11: -7.5}
