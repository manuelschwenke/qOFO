"""Rectangular AC optimal power flow of an isolated STS in Pyomo, on
pandapower's own admittance matrices, solved to global optimality by Gurobi
(``NonConvex=2``).  K3-SWP2 Layer A (author 2026-11-12: "the pandapower opf
convergence is very bad, if we want to use OPF we need to code it by our own
in pyomo").

The network model is the one pandapower's power flow solves:
* ``Ybus``, ``Yf``, ``Yt`` from ``makeYbus`` on the net's internal ``_ppc``
  after a power flow (lines with charging, three-winding transformers as three
  branches to their star point, taps and phase shifts, shunts);
* injections rebuilt from the element tables (``_ppc`` folds the sgens into
  the bus loads): loads with their ZIP voltage dependence and ``scaling``,
  fixed sgens, the free IBG reactive outputs;
* every ext_grid bus is a reference with its voltage phasor fixed (the fixed
  boundary of ``sts_boundary.isolate``; no single-slack restriction).
``check_model`` verifies all of this against a solved pandapower power flow.

Variables: real and imaginary bus voltages e, f (and |V| where a load is
constant-current), the IBG reactive outputs.  Quadratic equalities make the
problem nonconvex; Gurobi's spatial branch and bound returns the global
optimum within ``MIPGap`` or reports the remaining gap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyomo.environ as pyo

S_BASE = 100.0                    # MVA of the per-unit system of the model
GUROBI_OPTIONS = dict(NonConvex=2, MIPGap=1e-4, TimeLimit=300, FeasibilityTol=1e-7,
                      OptimalityTol=1e-7, OutputFlag=0, Threads=1)


@dataclass
class Grid:
    nb: int
    Y: Any                        # csr, pu on S_BASE
    Yf: Any
    Yt: Any
    f_bus: np.ndarray
    t_bus: np.ndarray
    base_kv: np.ndarray
    ref: Dict[int, complex]       # ppc bus -> fixed voltage phasor (pu)
    dead: List[int]               # ppc buses without an in-service connection
    lk: np.ndarray                # pandapower bus -> ppc bus
    branch_range: Dict[str, Tuple[int, int]]
    aux3w: Dict[int, int]         # trafo3w index -> ppc star bus
    loads: List[Tuple[int, float, float, float, float, float, float]]
    sgen_fixed: Dict[int, complex]  # ppc bus -> fixed sgen injection (pu)
    ibg: Dict[int, Tuple[int, float]]  # sgen idx -> (ppc bus, P pu)
    v0: np.ndarray                # complex voltages of the solved power flow


def grid_from_net(net, ibg: Sequence[int]) -> Grid:
    """Matrices and injections of ``net`` (a power flow must have been run)."""
    from pandapower.pypower.idx_brch import F_BUS, T_BUS, BR_STATUS
    from pandapower.pypower.idx_bus import BASE_KV, BUS_TYPE, NONE, VA, VM
    from pandapower.pypower.makeYbus import makeYbus
    ppc = net._ppc
    lk = np.asarray(net._pd2ppc_lookups["bus"])
    base = float(ppc["baseMVA"])
    Y, Yf, Yt = makeYbus(base, ppc["bus"], ppc["branch"])
    sc = base / S_BASE
    Y, Yf, Yt = (Y * sc).tocsr(), (Yf * sc).tocsr(), (Yt * sc).tocsr()
    nb = ppc["bus"].shape[0]
    vm = ppc["bus"][:, VM].real
    va = np.deg2rad(ppc["bus"][:, VA].real)
    v0 = vm * np.exp(1j * va)
    ref = {}
    for e in net.ext_grid.index[net.ext_grid.in_service.astype(bool)]:
        b = int(lk[int(net.ext_grid.at[e, "bus"])])
        ref[b] = float(net.ext_grid.at[e, "vm_pu"]) * np.exp(
            1j * math.radians(float(net.ext_grid.at[e, "va_degree"])))
    br = ppc["branch"]
    live = br[:, BR_STATUS].real > 0
    conn = set(br[live, F_BUS].real.astype(int)) | set(br[live, T_BUS].real.astype(int)) | set(ref)
    dead = [b for b in range(nb) if b not in conn or int(ppc["bus"][b, BUS_TYPE].real) == NONE]
    if len(net.gen) and net.gen.in_service.any():
        raise NotImplementedError("opf_rect: in-service gens are not modelled")
    for tab in ("storage", "ward", "xward", "motor", "asymmetric_load", "asymmetric_sgen",
                "dcline", "impedance", "svc", "tcsc", "ssc", "vsc"):
        if tab in net and len(net[tab]) and net[tab].get("in_service", True).any():
            raise NotImplementedError(f"opf_rect: element table {tab} is not modelled")
    loads = []
    for i in net.load.index[net.load.in_service.astype(bool)]:
        row = net.load.loc[i]
        s = float(row.get("scaling", 1.0))
        g = lambda c: float(row[c]) / 100.0 if c in row.index and np.isfinite(row[c]) else 0.0
        loads.append((int(lk[int(row.bus)]), float(row.p_mw) * s / S_BASE, float(row.q_mvar) * s / S_BASE,
                      g("const_z_p_percent"), g("const_i_p_percent"),
                      g("const_z_q_percent"), g("const_i_q_percent")))
    ibg_set = {int(s) for s in ibg}
    sgen_fixed: Dict[int, complex] = {}
    ibg_map = {}
    for s in net.sgen.index[net.sgen.in_service.astype(bool)]:
        b = int(lk[int(net.sgen.at[s, "bus"])])
        sc_s = float(net.sgen.at[s, "scaling"]) if "scaling" in net.sgen.columns else 1.0
        p = float(net.sgen.at[s, "p_mw"]) * sc_s / S_BASE
        q = float(net.sgen.at[s, "q_mvar"]) * sc_s / S_BASE
        if int(s) in ibg_set:
            ibg_map[int(s)] = (b, p)
        else:
            sgen_fixed[b] = sgen_fixed.get(b, 0j) + complex(p, q)
    aux = net._pd2ppc_lookups.get("aux", {}).get("trafo3w", np.array([], dtype=int))
    # the aux lookup holds pandapower bus numbers of the star points; map them
    # to ppc rows like every other bus (the toy net hid this: there they coincide)
    aux3w = {int(t): int(lk[int(a)]) for t, a in zip(net.trafo3w.index, aux)}
    return Grid(nb=nb, Y=Y, Yf=Yf, Yt=Yt, f_bus=br[:, F_BUS].real.astype(int),
                t_bus=br[:, T_BUS].real.astype(int), base_kv=ppc["bus"][:, BASE_KV].real,
                ref=ref, dead=dead, lk=lk, branch_range=dict(net._pd2ppc_lookups["branch"]),
                aux3w=aux3w, loads=loads, sgen_fixed=sgen_fixed, ibg=ibg_map, v0=v0)


def _i_base_ka(kv: float) -> float:
    return S_BASE / (math.sqrt(3.0) * kv)


def line_limits(net, g: Grid, lines: Sequence[int]) -> List[Tuple[int, str, float, int]]:
    """(branch row, end, I_max in pu, line) for both ends of each line;
    pandapower's line loading is max(i_from, i_to) / (max_i_ka * df * parallel)."""
    f0, _ = g.branch_range["line"]
    pos = {int(li): f0 + k for k, li in enumerate(net.line.index)}
    out = []
    for li in lines:
        r = pos[int(li)]
        imax = float(net.line.at[li, "max_i_ka"]) * float(net.line.at[li, "df"]) * float(net.line.at[li, "parallel"])
        out.append((r, "f", imax / _i_base_ka(g.base_kv[g.f_bus[r]]), int(li)))
        out.append((r, "t", imax / _i_base_ka(g.base_kv[g.t_bus[r]]), int(li)))
    return out


def trafo3w_terminals(net, g: Grid, t: int) -> Dict[str, Tuple[int, str]]:
    """Branch row and end of the hv, mv and lv terminal of a trafo3w."""
    f0, f1 = g.branch_range["trafo3w"]
    a = g.aux3w[int(t)]
    out = {}
    for side in ("hv", "mv", "lv"):
        b = int(g.lk[int(net.trafo3w.at[t, f"{side}_bus"])])
        hit = [(r, "f") for r in range(f0, f1) if g.f_bus[r] == b and g.t_bus[r] == a] + \
              [(r, "t") for r in range(f0, f1) if g.t_bus[r] == b and g.f_bus[r] == a]
        if len(hit) != 1:
            raise ValueError(f"trafo3w {t} {side}: {len(hit)} terminal branches")
        out[side] = hit[0]
    return out


def winding_limits(net, g: Grid, trafos: Sequence[int]) -> List[Tuple[int, str, float, int]]:
    """(branch row, end, I_max in pu, trafo) at each winding's terminal:
    pandapower's trafo3w loading is max over windings of i * vn * sqrt(3) / sn."""
    out = []
    for t in trafos:
        for side, (r, end) in trafo3w_terminals(net, g, t).items():
            b = g.f_bus[r] if end == "f" else g.t_bus[r]
            imax_ka = float(net.trafo3w.at[t, f"sn_{side}_mva"]) / (
                math.sqrt(3.0) * float(net.trafo3w.at[t, f"vn_{side}_kv"]))
            out.append((r, end, imax_ka / _i_base_ka(g.base_kv[b]), int(t)))
    return out


def _flows(g: Grid, V: np.ndarray, r: int, end: str, w: Optional[float] = None) -> Tuple[complex, complex]:
    """Current (pu) and power (pu) into branch ``r`` at its ``end`` bus.
    ``w``: inverse tap-ratio factor of a coupler hv branch whose tap is free
    (see ``tap_scale``); None = the matrices as built."""
    b = g.f_bus[r] if end == "f" else g.t_bus[r]
    if w is None:                                   # unchanged path of all runs before K3-SWP2-T free taps
        I = (g.Yf if end == "f" else g.Yt)[r, :] @ V
        return complex(I), complex(V[b] * np.conj(I))
    row = (g.Yf if end == "f" else g.Yt)[r, :].tocoo()
    I = 0j
    for c, y in zip(row.col, row.data):
        I += complex(y) * tap_scale(g, r, end, int(c), w) * V[c]
    return complex(I), complex(V[b] * np.conj(I))


def tap_scale(g: Grid, r: int, end: str, col: int, w):
    """Factor of the admittance entry (branch ``r``, ``end`` row, bus ``col``)
    when the ratio of the branch's from side changes from tau0 to tau0 / w
    (pandapower's tap on the hv side of a trafo3w, verified 2026-11-16 against
    makeYbus at other tap positions: only Yff ~ w^2 and Yft, Ytf ~ w change).
    ``w`` may be a float or a Pyomo expression; None = 1."""
    if w is None:
        return 1.0
    f, t = int(g.f_bus[r]), int(g.t_bus[r])
    if end == "f":
        return w * w if col == f else (w if col == t else 1.0)
    return w if col == f else 1.0


def tap_w(net, t: int, s: float) -> float:
    """Inverse ratio factor w of coupler ``t`` at a tap offset ``s`` (steps)
    from its present position: tau(s) / tau0 = (1 + (n0 + s) d) / (1 + n0 d)."""
    n0 = float(net.trafo3w.at[t, "tap_pos"]) - float(net.trafo3w.at[t, "tap_neutral"])
    d = float(net.trafo3w.at[t, "tap_step_percent"]) / 100.0
    return (1.0 + n0 * d) / (1.0 + (n0 + s) * d)


def _load_pq(ld, vm: float) -> complex:
    _, p0, q0, zp, ip, zq, iq = ld
    return complex(p0 * (zp * vm ** 2 + ip * vm + (1 - zp - ip)),
                   q0 * (zq * vm ** 2 + iq * vm + (1 - zq - iq)))


def check_model(net, g: Grid, trafos: Sequence[int], lines: Sequence[int]) -> Dict[str, float]:
    """The model against the solved pandapower power flow of ``net``: power
    balance at every non-reference bus (MW / Mvar), interface Q at the hv
    terminals, line and winding currents (kA)."""
    V = g.v0
    S = V * np.conj(g.Y @ V)
    inj = np.zeros(g.nb, dtype=complex)
    for ld in g.loads:
        inj[ld[0]] -= _load_pq(ld, abs(V[ld[0]]))
    for b, s in g.sgen_fixed.items():
        inj[b] += s
    for s, (b, p) in g.ibg.items():
        inj[b] += complex(p, float(net.res_sgen.at[s, "q_mvar"]) / S_BASE)
    free = [b for b in range(g.nb) if b not in g.ref and b not in g.dead]
    bal = float(np.max(np.abs(S[free] - inj[free]))) * S_BASE if free else 0.0
    dq = 0.0
    for t in trafos:
        r, end = trafo3w_terminals(net, g, t)["hv"]
        _, s = _flows(g, V, r, end)
        dq = max(dq, abs(s.imag * S_BASE - float(net.res_trafo3w.at[t, "q_hv_mvar"])))
    di = 0.0
    for r, end, _, li in line_limits(net, g, lines):
        i, _ = _flows(g, V, r, end)
        ref_ka = float(net.res_line.at[li, "i_from_ka" if end == "f" else "i_to_ka"])
        di = max(di, abs(abs(i) * _i_base_ka(g.base_kv[g.f_bus[r] if end == "f" else g.t_bus[r]]) - ref_ka))
    dw = 0.0
    for t in trafos:
        for side, (r, end) in trafo3w_terminals(net, g, t).items():
            i, _ = _flows(g, V, r, end)
            b = g.f_bus[r] if end == "f" else g.t_bus[r]
            dw = max(dw, abs(abs(i) * _i_base_ka(g.base_kv[b]) - float(net.res_trafo3w.at[t, f"i_{side}_ka"])))
    return dict(balance_mva=bal, iface_q_mvar=dq, line_i_ka=di, winding_i_ka=dw)


def build(net, g: Grid, *, ibg_bounds: Dict[int, Tuple[float, float]], v_buses: Sequence[int],
          band: Tuple[float, float], lines: Sequence[int], trafos: Sequence[int],
          cost: Sequence[float], hold: Optional[Dict[int, float]] = None,
          hold_tol_mvar: float = 0.05, v_init: Optional[np.ndarray] = None,
          q_init: Optional[Dict[int, float]] = None, total: Optional[float] = None,
          v_target: Optional[Dict[int, float]] = None,
          free_taps: Optional[Dict[int, Tuple[float, float, float]]] = None, common_taps: bool = False,
          band_by_bus: Optional[Dict[int, Tuple[float, float]]] = None):
    """Pyomo model: minimise sum_j cost_j * Q_hv,j (Mvar, import positive) of
    the interface transformers ``trafos`` with the interfaces in ``hold``
    (position -> Mvar) held, subject to the AC power flow, IBG envelopes,
    the band on ``v_buses``, line and winding current limits.  Initial point:
    ``v_init`` (complex, ppc order) and ``q_init`` (Mvar), default the base.

    ``free_taps`` (K3-SWP2-T, maximum deliverable shape): {position j: (s_lo,
    s_hi, s_init)} makes the tap offset s_j of coupler j (steps from the
    position the grid was built at) a continuous variable; its inverse ratio
    factor w_j = (1 + n0 d) / (1 + (n0 + s_j) d) scales the hv-branch entries
    (``tap_scale``).  ``common_taps``: one offset for all free couplers."""
    m = pyo.ConcreteModel()
    B = list(range(g.nb))
    m.e = pyo.Var(B, bounds=(-1.6, 1.6))
    m.f = pyo.Var(B, bounds=(-1.6, 1.6))
    v_start = g.v0 if v_init is None else v_init
    for b in B:
        m.e[b].value, m.f[b].value = float(v_start[b].real), float(v_start[b].imag)
    for b, v in g.ref.items():
        m.e[b].fix(float(v.real))
        m.f[b].fix(float(v.imag))
    for b in g.dead:
        if b not in g.ref:
            m.e[b].fix(0.0)
            m.f[b].fix(0.0)
    S = list(g.ibg)
    m.q = pyo.Var(S)
    for s in S:
        lo, hi = ibg_bounds[s]
        m.q[s].setlb(lo / S_BASE)
        m.q[s].setub(hi / S_BASE)
        q_start = float(net.res_sgen.at[s, "q_mvar"]) if q_init is None else float(q_init[s])
        m.q[s].value = min(max(q_start / S_BASE, lo / S_BASE), hi / S_BASE)
    i_buses = sorted({ld[0] for ld in g.loads if ld[4] or ld[6]})
    m.vm = pyo.Var(i_buses, bounds=(0.3, 1.6))
    for b in i_buses:
        m.vm[b].value = float(abs(v_start[b]))
    m.vm_def = pyo.Constraint(i_buses, rule=lambda m, b: m.vm[b] ** 2 == m.e[b] ** 2 + m.f[b] ** 2)

    def v2(b):
        return m.e[b] ** 2 + m.f[b] ** 2

    def vmag(b):
        return m.vm[b] if b in m.vm else None

    loads_at: Dict[int, list] = {}
    for ld in g.loads:
        loads_at.setdefault(ld[0], []).append(ld)
    ibg_at: Dict[int, list] = {}
    for s, (b, p) in g.ibg.items():
        ibg_at.setdefault(b, []).append((s, p))

    G, Bm = g.Y.real.tocsr(), g.Y.imag.tocsr()

    # free coupler taps: branch row -> position j, and the Ybus entries (star bus, hv bus) scaled by w_j
    tap_rows: Dict[int, int] = {}
    scale_y: Dict[Tuple[int, int], int] = {}
    # hv bus that is not a reference (TS included, K3-SWP2-T full model): its own diagonal entry holds
    # Yff0 of the coupler branch next to the other branches, so Yff0 (w^2 - 1) is added as a correction
    self_corr: Dict[int, List[Tuple[int, float, float]]] = {}
    w_init: Dict[int, float] = {}
    if free_taps:
        J = sorted(free_taps)
        m.s = pyo.Var(J)
        m.w = pyo.Var(J, bounds=(0.5, 2.0))
        m.w_def = pyo.ConstraintList()
        for j in J:
            t = trafos[j]
            r, end = trafo3w_terminals(net, g, t)["hv"]
            if end != "f":
                raise NotImplementedError(f"free tap of trafo3w {t}: the hv terminal must be the from end")
            fb, tb = int(g.f_bus[r]), int(g.t_bus[r])
            if fb not in g.ref:
                yff0 = complex(g.Yf[r, fb])
                self_corr.setdefault(fb, []).append((j, yff0.real, yff0.imag))
                scale_y[(fb, tb)] = j
            s_lo, s_hi, s0 = free_taps[j]
            n0 = float(net.trafo3w.at[t, "tap_pos"]) - float(net.trafo3w.at[t, "tap_neutral"])
            d = float(net.trafo3w.at[t, "tap_step_percent"]) / 100.0
            a = 1.0 + n0 * d
            m.s[j].setlb(float(s_lo))
            m.s[j].setub(float(s_hi))
            m.s[j].value = float(s0)
            w_init[j] = a / (a + d * float(s0))
            m.w[j].value = w_init[j]
            m.w_def.add(m.w[j] * (a + d * m.s[j]) == a)
            tap_rows[r] = j
            scale_y[(int(g.t_bus[r]), int(g.f_bus[r]))] = j
        if common_taps:
            for j in J[1:]:
                m.w_def.add(m.s[j] == m.s[J[0]])

    def _gy(M, k, b):
        """Admittance entry k of row b, scaled by w_j where a free tap acts on it."""
        if not scale_y:
            return M.data[k]
        j = scale_y.get((b, int(M.indices[k])))
        return M.data[k] if j is None else M.data[k] * m.w[j]

    def p_calc(b):
        lo, hi = G.indptr[b], G.indptr[b + 1]
        expr = sum(_gy(G, k, b) * (m.e[b] * m.e[G.indices[k]] + m.f[b] * m.f[G.indices[k]])
                   for k in range(lo, hi)) + \
            sum(_gy(Bm, k, b) * (m.f[b] * m.e[Bm.indices[k]] - m.e[b] * m.f[Bm.indices[k]])
                for k in range(Bm.indptr[b], Bm.indptr[b + 1]))
        if b in self_corr:
            expr = expr + sum(gff * (m.w[j] ** 2 - 1.0) for j, gff, _ in self_corr[b]) * v2(b)
        return expr

    def q_calc(b):
        expr = sum(_gy(G, k, b) * (m.f[b] * m.e[G.indices[k]] - m.e[b] * m.f[G.indices[k]])
                   for k in range(G.indptr[b], G.indptr[b + 1])) - \
            sum(_gy(Bm, k, b) * (m.e[b] * m.e[Bm.indices[k]] + m.f[b] * m.f[Bm.indices[k]])
                for k in range(Bm.indptr[b], Bm.indptr[b + 1]))
        if b in self_corr:
            expr = expr - sum(bff * (m.w[j] ** 2 - 1.0) for j, _, bff in self_corr[b]) * v2(b)
        return expr

    def p_inj(b):
        out = g.sgen_fixed.get(b, 0j).real + sum(p for _, p in ibg_at.get(b, []))
        for _, p0, _, zp, ip, _, _ in loads_at.get(b, []):
            out = out - p0 * (zp * v2(b) + ip * (vmag(b) if ip else 0) + (1 - zp - ip))
        return out

    def q_inj(b):
        out = g.sgen_fixed.get(b, 0j).imag + sum(m.q[s] for s, _ in ibg_at.get(b, []))
        for _, _, q0, _, _, zq, iq in loads_at.get(b, []):
            out = out - q0 * (zq * v2(b) + iq * (vmag(b) if iq else 0) + (1 - zq - iq))
        return out

    free = [b for b in B if b not in g.ref and b not in g.dead]
    m.p_bal = pyo.Constraint(free, rule=lambda m, b: p_calc(b) == p_inj(b))
    m.q_bal = pyo.Constraint(free, rule=lambda m, b: q_calc(b) == q_inj(b))
    vb = [int(g.lk[int(b)]) for b in v_buses]
    # band_by_bus (2026-11-21, OPF reference of the C+I declaration in closed loop): a band per monitored
    # pandapower bus, e.g. widened to the present voltage where a bus is already outside the band, so that the
    # unchanged state stays feasible; default: ``band`` for every bus (unchanged K3 behaviour).
    bnd = {int(g.lk[int(b)]): tuple((band_by_bus or {}).get(int(b), band)) for b in v_buses}
    m.v_lo = pyo.Constraint(vb, rule=lambda m, b: v2(b) >= bnd[b][0] ** 2)
    m.v_hi = pyo.Constraint(vb, rule=lambda m, b: v2(b) <= bnd[b][1] ** 2)

    def current(r, end):
        Ym = (g.Yf if end == "f" else g.Yt)[r, :].tocoo()
        if r not in tap_rows:
            ir = sum(float(y.real) * m.e[c] - float(y.imag) * m.f[c] for c, y in zip(Ym.col, Ym.data))
            ii = sum(float(y.real) * m.f[c] + float(y.imag) * m.e[c] for c, y in zip(Ym.col, Ym.data))
            return ir, ii
        wj = m.w[tap_rows[r]]
        sc = {int(c): tap_scale(g, r, end, int(c), wj) for c in Ym.col}
        ir = sum(sc[int(c)] * (float(y.real) * m.e[c] - float(y.imag) * m.f[c]) for c, y in zip(Ym.col, Ym.data))
        ii = sum(sc[int(c)] * (float(y.real) * m.f[c] + float(y.imag) * m.e[c]) for c, y in zip(Ym.col, Ym.data))
        return ir, ii

    lim = line_limits(net, g, lines) + winding_limits(net, g, trafos)
    m.I = pyo.ConstraintList()
    for r, end, imax, _ in lim:
        ir, ii = current(r, end)
        m.I.add(ir ** 2 + ii ** 2 <= imax ** 2)
    m.qif = pyo.Var(range(len(trafos)))
    m.qif_def = pyo.ConstraintList()
    for j, t in enumerate(trafos):
        r, end = trafo3w_terminals(net, g, t)["hv"]
        b = g.f_bus[r] if end == "f" else g.t_bus[r]
        ir, ii = current(r, end)
        m.qif_def.add(m.qif[j] == m.f[b] * ir - m.e[b] * ii)
        _, s0 = _flows(g, v_start, r, end, w_init.get(tap_rows.get(r)) if r in tap_rows else None)
        m.qif[j].value = float(s0.imag)
    m.hold = pyo.ConstraintList()
    for j, qv in (hold or {}).items():
        m.hold.add(m.qif[j] >= (qv - hold_tol_mvar) / S_BASE)
        m.hold.add(m.qif[j] <= (qv + hold_tol_mvar) / S_BASE)
    if total is not None:
        m.hold.add(sum(m.qif[j] for j in range(len(trafos))) >= (total - hold_tol_mvar) / S_BASE)
        m.hold.add(sum(m.qif[j] for j in range(len(trafos))) <= (total + hold_tol_mvar) / S_BASE)
    if v_target is None:
        m.obj = pyo.Objective(expr=sum(float(c) * m.qif[j] for j, c in enumerate(cost)), sense=pyo.minimize)
    else:
        # E4: smallest voltage displacement of the monitored buses from v_target
        # (|V| of the zero-request state), sum of squares (pu^2)
        m.vmon = pyo.Var(vb, bounds=(0.3, 1.6))
        for b in vb:
            m.vmon[b].value = float(abs(v_start[b]))
        m.vmon_def = pyo.Constraint(vb, rule=lambda m, b: m.vmon[b] ** 2 == m.e[b] ** 2 + m.f[b] ** 2)
        m.obj = pyo.Objective(expr=sum((m.vmon[b] - float(v_target[b])) ** 2 for b in vb), sense=pyo.minimize)
    return m


IPOPT_OPTIONS = dict(tol=1e-9, constr_viol_tol=1e-8, max_iter=3000, print_level=0)


def solve_ipopt(m, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Ipopt (local, from the base state the model is initialised with).  The
    binary comes with the IDAES extensions (``idaes get-extensions``, release
    3.4.2, 2026-11-12); importing idaes puts it on the path."""
    import idaes  # noqa: F401 -- adds the IDAES binary directory to PATH
    opt = pyo.SolverFactory("ipopt")
    for k, v in {**IPOPT_OPTIONS, **(options or {})}.items():
        opt.options[k] = v
    import time as _t
    t0 = _t.perf_counter()
    res = opt.solve(m, load_solutions=False)
    tc = str(res.solver.termination_condition)
    out = dict(status=tc, sol_count=0, runtime_s=_t.perf_counter() - t0)
    if tc in ("optimal", "locallyOptimal"):
        m.solutions.load_from(res)
        out.update(sol_count=1, obj=float(pyo.value(m.obj)))
    return out


def solve(m, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Gurobi (global, NonConvex=2); objective, best bound and gap."""
    opt = pyo.SolverFactory("gurobi_direct")
    for k, v in {**GUROBI_OPTIONS, **(options or {})}.items():
        opt.options[k] = v
    res = opt.solve(m, warmstart=True, load_solutions=False)
    gm = opt._solver_model
    status = int(gm.Status)
    out = dict(status=status, sol_count=int(gm.SolCount), runtime_s=float(gm.Runtime))
    if gm.SolCount > 0:
        m.solutions.load_from(res)
        out.update(obj=float(gm.ObjVal))
        try:
            out.update(bound=float(gm.ObjBound), gap=float(gm.MIPGap))
        except Exception:  # noqa: BLE001 -- a convex continuous model has no MIP bound
            out.update(bound=float(gm.ObjVal), gap=0.0)
    return out


def solution(m, g: Grid) -> Tuple[np.ndarray, Dict[int, float]]:
    """Complex bus voltages (pu) and IBG reactive outputs (Mvar)."""
    V = np.array([complex(pyo.value(m.e[b]), pyo.value(m.f[b])) for b in range(g.nb)])
    q = {int(s): float(pyo.value(m.q[s])) * S_BASE for s in m.q}
    return V, q


def taps_solution(m) -> Dict[int, Tuple[float, float]]:
    """Free taps of a solved model: {position j: (offset s_j in steps, w_j)}; {} without free taps."""
    if not hasattr(m, "s"):
        return {}
    return {int(j): (float(pyo.value(m.s[j])), float(pyo.value(m.w[j]))) for j in m.s}
