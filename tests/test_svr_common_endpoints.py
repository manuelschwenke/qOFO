"""
Tests for the common endpoints read by S2 (2026-11-20)
=====================================================

The STS sends, besides the box declared to the TS-OFO, the flow changes with
ALL converters at their lower or at their upper bound ("common endpoints").
S2 reads them instead of q_min/q_max, so its line between the neutral point
and an endpoint stays realisable when the declared box is the joint box.

Author: Manuel Schwenke / Claude Code (2026-11-20)
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from controller.joint_cair import interval_box
from controller.svr_controller import SVRZoneController
from core.message import CapabilityMessage


def _endpoints(S, dn, up):
    a, b = S @ up, S @ dn
    return np.minimum(a, b), np.maximum(a, b)


def test_common_endpoints_equal_interval_when_signs_are_uniform():
    rng = np.random.default_rng(3)
    S = -rng.uniform(0.02, 0.9, size=(3, 8))          # every column one sign (as in all R2 states)
    dn, up = -rng.uniform(5, 60, 8), rng.uniform(5, 60, 8)
    cmin, cmax = _endpoints(S, dn, up)
    imin, imax = interval_box(S, dn, up)
    assert np.allclose(cmin, imin) and np.allclose(cmax, imax)
    assert np.allclose(cmin, S @ up)                   # the lower edge is ONE realisable vector


def test_message_defaults_carry_no_common_endpoints():
    m = CapabilityMessage("a", "b", 0, np.array([1, 2]), np.zeros(2), np.zeros(2))
    assert m.q_common_min_mvar is None and m.q_common_max_mvar is None


def _svr_stub():
    return SimpleNamespace(pcc_trafo_indices=[1, 2], _cap={})


def test_s2_reads_common_endpoints_when_sent():
    m = CapabilityMessage("a", "b", 0, np.array([1, 2, 9]), np.array([-5.0, -6.0, -7.0]),
                          np.array([5.0, 6.0, 7.0]), q_neutral_mvar=np.array([1.0, 2.0, 3.0]),
                          q_common_min_mvar=np.array([-50.0, -60.0, -70.0]),
                          q_common_max_mvar=np.array([50.0, 60.0, 70.0]))
    s = _svr_stub()
    SVRZoneController.receive_capability(s, m)
    assert s._cap == {1: (-50.0, 50.0, 1.0), 2: (-60.0, 60.0, 2.0)}


def test_s2_falls_back_to_the_declared_box():
    m = CapabilityMessage("a", "b", 0, np.array([1, 2]), np.array([-5.0, -6.0]), np.array([5.0, 6.0]))
    s = _svr_stub()
    SVRZoneController.receive_capability(s, m)
    assert s._cap[1][:2] == (-5.0, 5.0) and np.isnan(s._cap[1][2])
