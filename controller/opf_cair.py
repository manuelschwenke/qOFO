"""OPF reference of the C+I declaration (2026-11-21, CAIR arms of R2; author: "set it up with the OPF arm").

``dso_cair_mode="opf_ci"``: every STS declares the C+I set of :func:`controller.joint_cair.common_individual_set`,

    dq = c g + d,   c in [c_lo, c_hi],   d in [d_lo, d_hi],

with the controller's own common direction ``g`` and the controller's own IBG bounds, but sized by an AC optimal
power flow of the STS instead of the linear model: each of the 2^(n+1) corners must be reached by one IBG setpoint
vector that satisfies the AC power flow, the IBG bounds, the STS voltage band on the monitored buses and the line
and winding current limits.  The objective is the same (maximum sum of the logarithms of all half-widths).  The
shape stays that of the adopted declaration, so the difference to the linear C+I is the model alone (AC power flow,
voltage band, currents).

The model is the fixed-boundary model of Ch 11 (K3): the STS cut out of the plant network at the present state,
every coupler primary an ideal source at its present voltage phasor, taps and tertiary banks held, IBGs at their
present outputs (``experiments/ch_12_case3_sts_support/opf_rect.py``, K3 0837683, Pyomo + Ipopt).  It reads the
PLANT network, so it is an oracle reference, not something the cascade's controllers know.  A monitored bus that is
already outside the band keeps its present voltage as its limit (it may not move further out), so the unchanged
state is always admissible; IBG bounds are widened to the present output likewise.

Call only where the TSO reads the declaration (its dispatch steps): about 0.5-1 s per STS (isolation, 16 network
copies, one Ipopt solve).
"""
from __future__ import annotations

import itertools
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

EPS_MVAR = 0.1          # lower bound of every half-width (as eps in joint_cair: the logarithm stays finite)
HALF_MAX_MVAR = 500.0   # upper bound of every half-width


def sts_buses(net, hv) -> Tuple[list, list]:
    """(primary buses of the couplers, inner buses of the STS) -- as ``sts_boundary.sts_buses`` (K3)."""
    trafos = [int(t) for t in hv.coupling_trafo_indices]
    prim = [int(net.trafo3w.at[t, "hv_bus"]) for t in trafos]
    inner = set(int(b) for b in hv.bus_indices)
    inner |= {int(net.trafo3w.at[t, "mv_bus"]) for t in trafos}
    inner |= {int(net.trafo3w.at[t, "lv_bus"]) for t in trafos}
    inner |= set(int(b) for b in getattr(hv, "internal_aux_bus_indices", ()))
    for _, row in net.trafo.iterrows():
        hb, lb = int(row["hv_bus"]), int(row["lv_bus"])
        if hb in inner or lb in inner:
            inner |= {hb, lb}
    return prim, sorted(inner)


def isolate(net, hv):
    """The STS behind ideal sources at the present phasors of the coupler primaries, no plant controllers, IBGs at
    their present outputs, base power flow solved (as ``sts_boundary.isolate`` + ``k3_swp2_cap.layer_a_net``)."""
    import pandapower as pp
    prim, inner = sts_buses(net, hv)
    sub = pp.select_subnet(net, sorted(set(inner) | set(prim)), include_results=True, keep_everything_else=True)
    sub.controller = sub.controller.iloc[0:0]
    for b in prim:
        pp.create_ext_grid(sub, bus=int(b), vm_pu=float(net.res_bus.at[b, "vm_pu"]),
                           va_degree=float(net.res_bus.at[b, "va_degree"]), name=f"opf_cair_source_{int(b)}")
    for s in sub.sgen.index:
        if s in sub.res_sgen.index and np.isfinite(sub.res_sgen.at[s, "q_mvar"]):
            sub.sgen.at[s, "q_mvar"] = float(sub.res_sgen.at[s, "q_mvar"])
    pp.runpp(sub, calculate_voltage_angles=True)
    return sub, prim


def opf_ci_declaration(net, hv, *, g: Sequence[float], der_indices: Sequence[int], q_min: Sequence[float],
                       q_max: Sequence[float], band: Tuple[float, float], accept: bool = False) -> Dict[str, Any]:
    """C+I set of the STS ``hv`` sized by AC-OPF (see module docstring).

    ``g``: the controller's common direction (as in ``common_individual_set``); ``der_indices``, ``q_min``,
    ``q_max``: the controller's IBG bounds (Mvar, absolute).  Returns a dict with ``ok`` and, if ok, ``q_min`` /
    ``q_max`` (box around the set, deltas from the base interface flows, the form of the message), ``facets``
    (N, lo, hi; deltas), ``g``, ``c_lo``, ``c_hi``, ``d_lo``, ``d_hi``, ``q_base``, ``status``, ``runtime_s`` and,
    with ``accept``, the acceptance power flow of every corner (max deviation of the interface flows, lowest
    voltage margin)."""
    import pyomo.environ as pyo
    from controller.joint_cair import zonotope_facets
    from experiments.ch_12_case3_sts_support import opf_rect as orc

    t0 = time.perf_counter()
    out: Dict[str, Any] = dict(ok=False)
    try:
        sub, prim = isolate(net, hv)
    except Exception as exc:  # noqa: BLE001 -- reported, the caller keeps the linear declaration
        out.update(status=f"isolate: {type(exc).__name__}: {exc}", runtime_s=time.perf_counter() - t0)
        return out
    trafos = [int(t) for t in hv.coupling_trafo_indices]
    n = len(trafos)
    g = np.asarray(g, dtype=np.float64)
    ibg = [int(s) for s in der_indices]
    bounds: Dict[int, Tuple[float, float]] = {}
    for s, lo, hi in zip(ibg, q_min, q_max):
        q_now = float(sub.res_sgen.at[s, "q_mvar"])
        bounds[s] = (min(float(lo), q_now), max(float(hi), q_now))
    v_buses = [int(b) for b in hv.bus_indices if int(b) in sub.bus.index]
    vlo, vhi = float(band[0]), float(band[1])
    band_by_bus = {}
    for b in v_buses:
        v = float(sub.res_bus.at[b, "vm_pu"])
        band_by_bus[b] = (min(vlo, v), max(vhi, v))
    lines = [int(li) for li in hv.line_indices
             if int(sub.line.at[li, "from_bus"]) not in prim and int(sub.line.at[li, "to_bus"]) not in prim]
    q_base = np.array([float(sub.res_trafo3w.at[t, "q_hv_mvar"]) for t in trafos])
    SB = orc.S_BASE
    try:
        grid = orc.grid_from_net(sub, ibg)
        M = pyo.ConcreteModel()
        M.ch = pyo.Var(bounds=(EPS_MVAR / SB, HALF_MAX_MVAR / SB), initialize=1.0 / SB)
        M.cl = pyo.Var(bounds=(EPS_MVAR / SB, HALF_MAX_MVAR / SB), initialize=1.0 / SB)
        M.ah = pyo.Var(range(n), bounds=(EPS_MVAR / SB, HALF_MAX_MVAR / SB), initialize=1.0 / SB)
        M.al = pyo.Var(range(n), bounds=(EPS_MVAR / SB, HALF_MAX_MVAR / SB), initialize=1.0 / SB)
        M.link = pyo.ConstraintList()
        corners = list(itertools.product((0, 1), repeat=n + 1))      # bits 0..n-1 individual, bit n common
        for k, bits in enumerate(corners):
            mk = orc.build(sub, grid, ibg_bounds=bounds, v_buses=v_buses, band=(vlo, vhi), lines=lines,
                           trafos=trafos, cost=[0.0] * n, band_by_bus=band_by_bus)
            mk.obj.deactivate()
            M.add_component(f"c{k}", mk)
            tc = M.ch if bits[n] else -M.cl
            for j in range(n):
                M.link.add(mk.qif[j] == q_base[j] / SB + float(g[j]) * tc + (M.ah[j] if bits[j] else -M.al[j]))
        M.obj = pyo.Objective(expr=pyo.log(M.ch) + pyo.log(M.cl)
                              + sum(pyo.log(M.ah[j]) + pyo.log(M.al[j]) for j in range(n)), sense=pyo.maximize)
        info = orc.solve_ipopt(M)
    except Exception as exc:  # noqa: BLE001
        out.update(status=f"opf: {type(exc).__name__}: {exc}", runtime_s=time.perf_counter() - t0)
        return out
    out.update(status=str(info.get("status")), runtime_s=time.perf_counter() - t0, q_base=q_base)
    if not info.get("sol_count"):
        return out
    c_hi, c_lo = float(pyo.value(M.ch)) * SB, -float(pyo.value(M.cl)) * SB
    d_hi = np.array([float(pyo.value(M.ah[j])) * SB for j in range(n)])
    d_lo = -np.array([float(pyo.value(M.al[j])) * SB for j in range(n)])
    out.update(ok=True, g=g, c_lo=c_lo, c_hi=c_hi, d_lo=d_lo, d_hi=d_hi,
               q_min=d_lo + np.minimum(c_lo * g, c_hi * g), q_max=d_hi + np.maximum(c_lo * g, c_hi * g),
               facets=zonotope_facets(np.hstack([np.eye(n), g.reshape(-1, 1)]), np.r_[d_lo, c_lo], np.r_[d_hi, c_hi]))
    if accept:
        import copy
        import pandapower as pp
        try:
            dev, vmarg = [], []
            for k, bits in enumerate(corners):
                _, q = orc.solution(getattr(M, f"c{k}"), grid)
                chk = copy.deepcopy(sub)
                for s, qv in q.items():
                    chk.sgen.at[s, "q_mvar"] = qv
                pp.runpp(chk, calculate_voltage_angles=True)
                target = q_base + g * (c_hi if bits[n] else c_lo) + np.where(np.array(bits[:n]) == 1, d_hi, d_lo)
                dev.append(float(np.max(np.abs(chk.res_trafo3w.loc[trafos, "q_hv_mvar"].to_numpy() - target))))
                vm = chk.res_bus.loc[v_buses, "vm_pu"].to_numpy()
                lo_b = np.array([band_by_bus[b][0] for b in v_buses])
                hi_b = np.array([band_by_bus[b][1] for b in v_buses])
                vmarg.append(float(np.min(np.minimum(vm - lo_b, hi_b - vm))))
            out.update(accept_max_dev_mvar=float(max(dev)), accept_min_v_margin_pu=float(min(vmarg)))
        except Exception as exc:  # noqa: BLE001 -- a check only; never stops the run
            out.update(accept_error=f"{type(exc).__name__}: {exc}")
    return out
