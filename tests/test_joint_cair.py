"""
Tests for the jointly realisable capability box (joint CAIR, 2026-11-20)
=======================================================================

``controller.joint_cair.joint_capability_box`` returns the largest box around
the present interface flows whose corners are all realisable by one DER change
inside the headroom box; ``dso_cair_mode="joint_box"`` makes the STS controller
declare it instead of the per-interface intervals (default ``"interval"``).

Author: Manuel Schwenke / Claude Code (2026-11-20)
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linprog

from configs.config import MultiTSOConfig
from controller.dso_controller import DSOControllerConfig
from controller.joint_cair import interval_box, joint_capability_box

#: Sensitivity of STS 2 at W6 (K3 run 0004, interface rows, 10 IBGs; four columns without headroom are added).
S = np.array([
    [-0.101, -0.121, -0.136, -0.085, -0.101, -0.121, -0.086, -0.861, -0.085, -0.052],
    [-0.650, -0.452, -0.301, -0.211, -0.650, -0.452, -0.212, -0.071, -0.211, -0.334],
    [-0.249, -0.427, -0.563, -0.704, -0.249, -0.427, -0.702, -0.068, -0.704, -0.614],
])
DN = np.array([-40.0, -30.0, -35.0, -25.0, -40.0, 0.0, -20.0, -30.0, -25.0, -15.0])
UP = np.array([50.0, 38.0, 44.0, 31.0, 50.0, 0.0, 25.0, 38.0, 31.0, 19.0])


def _realisable(dq: np.ndarray) -> bool:
    r = linprog(np.zeros(S.shape[1]), A_eq=S, b_eq=dq, bounds=list(zip(DN, UP)), method="highs")
    return r.status == 0


def test_defaults_keep_the_interval_form():
    assert MultiTSOConfig.__dataclass_fields__["dso_cair_mode"].default == "interval"
    assert DSOControllerConfig.__dataclass_fields__["cair_mode"].default == "interval"


def test_joint_box_contains_the_operating_point_and_lies_inside_the_interval_box():
    jmin, jmax, info = joint_capability_box(S, DN, UP)
    imin, imax = interval_box(S, DN, UP)
    assert info["status"] in ("optimal", "optimal_inaccurate")
    assert np.all(jmin <= 1e-9) and np.all(jmax >= -1e-9)
    assert np.all(jmin >= imin - 1e-6) and np.all(jmax <= imax + 1e-6)
    assert np.sum(jmax - jmin) < np.sum(imax - imin)       # strictly smaller here (coupled interfaces)


def test_every_corner_of_the_joint_box_is_realisable():
    jmin, jmax, _ = joint_capability_box(S, DN, UP)
    for bits in itertools.product((0, 1), repeat=3):
        corner = np.where(np.array(bits) == 1, jmax, jmin) * (1 - 1e-6)
        assert _realisable(corner), bits


def test_interval_corners_are_not_all_realisable():
    """The reason for the joint box: some corner of the interval box is unreachable."""
    imin, imax = interval_box(S, DN, UP)
    bad = [bits for bits in itertools.product((0, 1), repeat=3)
           if not _realisable(np.where(np.array(bits) == 1, imax, imin))]
    assert bad


def test_no_headroom_gives_a_zero_box():
    jmin, jmax, info = joint_capability_box(S, np.zeros(10), np.zeros(10))
    assert info["status"] == "trivial"
    assert np.allclose(jmin, 0.0) and np.allclose(jmax, 0.0)
