"""Q-envelope factor in the op_diagram string (K3-SWP, 2026-11-12).

The controller bounds (ActuatorBounds) and the plant clip (_qv_capability)
must agree for every diagram, P and factor; a diagram without the suffix must
give exactly what it gave before.
"""
import numpy as np
import pytest

from controller.der_qv_local_loop import _qv_capability
from core.actuator_bounds import (RESERVED_OP_DIAGRAM, ActuatorBounds, split_q_envelope,
                                  with_q_envelope)

DIAGRAMS = ("VDE-AR-N-4120-v2", RESERVED_OP_DIAGRAM, "STATCOM")
P_RATIOS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.5, 1.0, 1.4)


def _bounds(diagrams, sn):
    n = len(diagrams)
    return ActuatorBounds(
        der_indices=np.arange(n), der_s_rated_mva=np.asarray(sn, float),
        der_p_max_mw=np.asarray(sn, float), oltc_indices=np.array([], dtype=np.int64),
        oltc_tap_min=np.array([], dtype=np.int64), oltc_tap_max=np.array([], dtype=np.int64),
        shunt_indices=np.array([], dtype=np.int64), shunt_q_mvar=np.array([], dtype=float),
        der_op_diagrams=list(diagrams))


def test_split_and_compose():
    assert split_q_envelope("VDE-AR-N-4120-v2") == ("VDE-AR-N-4120-v2", 1.0)
    s = with_q_envelope(RESERVED_OP_DIAGRAM, 0.5)
    assert split_q_envelope(s) == (RESERVED_OP_DIAGRAM, 0.5)
    assert split_q_envelope(with_q_envelope(s, 4.0)) == (RESERVED_OP_DIAGRAM, 2.0)
    assert with_q_envelope(s, 2.0) == RESERVED_OP_DIAGRAM
    for bad in ("VDE-AR-N-4120-v2|q*0", "VDE-AR-N-4120-v2|q*-1", "VDE-AR-N-4120-v2|q*nan"):
        with pytest.raises(ValueError):
            split_q_envelope(bad)


@pytest.mark.parametrize("diagram", DIAGRAMS)
@pytest.mark.parametrize("factor", (0.5, 2.0))
def test_controller_and_plant_scale_alike(diagram, factor):
    sn = 70.0
    scaled = with_q_envelope(diagram, factor)
    for pr in P_RATIOS:
        p = pr * sn
        lo0, hi0 = _qv_capability(sn, diagram, p)
        lo1, hi1 = _qv_capability(sn, scaled, p)
        assert (lo1, hi1) == pytest.approx((factor * lo0, factor * hi0), abs=1e-12)
        b0 = _bounds([diagram], [sn]).compute_der_q_bounds(np.array([p]))
        b1 = _bounds([scaled], [sn]).compute_der_q_bounds(np.array([p]))
        # controller == plant, with and without the factor
        assert (b0[0][0], b0[1][0]) == pytest.approx((lo0, hi0), abs=1e-12)
        assert (b1[0][0], b1[1][0]) == pytest.approx((lo1, hi1), abs=1e-12)


def test_unsuffixed_values_unchanged():
    # spot values of the VDE box and the reserved box (unchanged by the option)
    assert _qv_capability(100.0, "VDE-AR-N-4120-v2", 5.0) == (0.0, 0.0)
    assert _qv_capability(100.0, "VDE-AR-N-4120-v2", 50.0) == pytest.approx((-33.0, 41.0))
    assert _qv_capability(100.0, RESERVED_OP_DIAGRAM, 0.0) == pytest.approx((-33.0, 41.0))
