"""K3-SWP2-B: boundary blocks as a task axis, the shift at the sources and the
coupler relay re-settling (toy net)."""
from types import SimpleNamespace

import numpy as np
import pandapower as pp
import pytest

from experiments.ch_12_case3_sts_support import k3_swp2 as k
from experiments.ch_12_case3_sts_support import k3_swp2_cap as ka
from experiments.ch_12_case3_sts_support import swp2_variants as v2


def test_presets():
    main = k.BLOCK_PRESETS["main"]
    assert [b for b, _ in main] == ["c-0.02", "c-0.01", "c+0.00", "c+0.01", "c+0.02", "u1", "u2", "u3"]
    assert {t for _, t in main} == {"held"}
    relay = k.BLOCK_PRESETS["relay"]
    assert len(relay) == 7 and "c+0.00" not in [b for b, _ in relay] and {t for _, t in relay} == {"relay"}
    assert k.BLOCKS["u1"] == (0.02, 0.0, -0.02) and k.BLOCKS["u3"] == (0.0, -0.02, 0.02)


def test_parse_blocks():
    assert k.parse_blocks("c-0.02:held,u1:held,c+0.02:relay") == [
        ("c-0.02", "held"), ("u1", "held"), ("c+0.02", "relay")]
    for bad in ("c+0.00:relay", "c+0.03:held", "u1:frozen"):
        with pytest.raises(ValueError):
            k.parse_blocks(bad)


def test_shift_map():
    assert k.shift_map("u2") == {0: -0.02, 1: 0.02, 2: 0.0}
    assert k.shift_map("c-0.01") == {0: -0.01, 1: -0.01, 2: -0.01, 3: -0.01}   # also an added 4th
    assert k.shift_str("u1") == "+0.02 +0.00 -0.02"


def test_task_list_skips_unequal_for_coupler_variants():
    tl = k.task_list(list(v2.VARIANTS), list(k.WINDOWS), k.BLOCK_PRESETS["main"])
    n_cpl = sum(1 for v in v2.VARIANTS if k.coupler_variant(v))
    assert n_cpl == 8
    assert len(tl) == 2 * (len(v2.VARIANTS) * 5 + (len(v2.VARIANTS) - n_cpl) * 3)
    assert not any(v in ("T23_S", "T1234_U") and b.startswith("u") for v, _, b, _, _ in tl)


def _snap(shift=None, taps="held"):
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
    hv = SimpleNamespace(coupling_trafo_indices=(0,), sgen_indices=(0,), bus_indices=(b1, b3),
                         line_indices=(0,))
    cfg = SimpleNamespace(oltc_init_v_target_pu=1.03, coupler_relay_tol_pu=0.02)
    s = dict(isolated=True, net=net, hv=hv, config=cfg)
    if shift is not None:
        s.update(boundary_shift_pu=shift, boundary_taps=taps)
    return s


def test_shift_reaches_source_and_zero_shift_is_identity():
    net0, sets0, _ = ka.layer_a_net(_snap(), band=(0.9, 1.1))
    netz, setsz, _ = ka.layer_a_net(_snap({0: 0.0}), band=(0.9, 1.1))
    assert setsz.q_base == pytest.approx(sets0.q_base, abs=1e-9)
    net, sets, _ = ka.layer_a_net(_snap({0: 0.03}), band=(0.9, 1.1))
    assert float(net.ext_grid.at[0, "vm_pu"]) == pytest.approx(1.03)
    assert sets.boundary["shift_pu"] == [0.03] and sets.boundary["ext_vm_pu_snap"] == [1.0]
    assert float(net.res_bus.at[0, "vm_pu"]) == pytest.approx(1.03, abs=1e-9)
    assert sets.boundary["base_admissible"] and sets.boundary["tap_before"] == sets.boundary["tap_after"]
    assert sets0.boundary["shift_pu"] is None and sets0.boundary["base_admissible"]


def test_inadmissible_base_is_recorded():
    net, sets, _ = ka.layer_a_net(_snap({0: 0.08}), band=(0.9, 1.05))
    b = sets.boundary
    assert not b["base_admissible"] and "band" in b["base_reason"] and b["vm_mon_max_base"] > 1.05


def test_relay_moves_tap_back_into_band():
    net, sets, _ = ka.layer_a_net(_snap({0: 0.08}, "relay"), band=(0.9, 1.1))
    b = sets.boundary
    assert b["relay_band"] == pytest.approx([1.01, 1.05])
    assert b["vm_mv_pre_relay"][0] > 1.05
    assert b["tap_after"] != b["tap_before"]
    assert 1.01 - 1e-3 <= b["vm_mv_post_relay"][0] <= 1.05 + 1e-3
    assert len(net.controller) == 0                       # relays removed again: taps held for the OPF
    assert int(net.trafo3w.at[0, "tap_pos"]) == b["tap_after"][0]
    assert np.isfinite(sets.q_base).all()
