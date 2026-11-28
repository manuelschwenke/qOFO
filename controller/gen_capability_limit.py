"""
Excitation limits of the synchronous machines (plant side).
============================================================

The controllers bound each machine's reactive power by its capability curve at
the current active power and terminal voltage (Milano §12.2.1,
:func:`core.actuator_bounds.compute_generator_q_limits`).  The plant capped it
only at the static box ``±0.5·sn_mva`` of ``network/ieee39/build.py``, so a
machine whose voltage set-point demanded more delivered Q beyond its
stator-current limit in every variant that does not enforce the curve itself
(Case 1, SVR: G3 at 400 Mvar against 319 Mvar; daily log 2026-11-11b).

:class:`GenCapabilityLimit` is the over- and under-excitation limiter (OEL/UEL)
of the plant.  In the same ``run_control`` loop as the DER Q(V) loops it keeps
``min_q_mvar`` / ``max_q_mvar`` of every machine on the capability curve at the
machine's solved active power and terminal voltage; ``enforce_q_lims`` does the
rest: at a limit the machine is PQ, Q stays on the limit and the terminal
voltage falls below the AVR set-point.  The limiter acts at once (no
inverse-time overload), consistent with the quasi-static plant step.

* ``initialize_control`` writes the limits at the operating point the solve
  starts from (the previous solution), so most solves need no extra pass.
* ``is_converged`` accepts a solution when every machine lies within
  ``tol_mvar`` of the curve at its solved P and V and no machine is held at a
  limit that has since moved by more than ``tol_mvar``.
* ``control_step`` rewrites the limits at the solved point; pandapower then
  re-solves.

A solve in which no machine reaches its curve is the same power flow as
without the limiter.  The machine parameters are the controllers' own
(:func:`core.actuator_bounds.generator_parameters_for_type`), so plant and
controller model share one curve; the controllers still see only measured Q
and V.  The reference machine (``slack``) keeps
:class:`controller.slack_q_limit.SlackQLimit`.

Author: Manuel Schwenke / Claude Code (2026-11-11)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandapower as pp
from pandapower.control.basic_controller import Controller

from core.actuator_bounds import (
    GeneratorParameters,
    compute_generator_q_limits,
    generator_parameters_for_type,
)

__all__ = ["GenCapabilityLimit", "install_gen_capability_limits"]

#: A machine whose Q lies this close to a written limit is held there (PQ).
_CLAMP_MVAR = 1e-3


class GenCapabilityLimit(Controller):
    """Hold every listed machine's Q on its capability curve (OEL and UEL)."""

    def __init__(
        self,
        net: pp.pandapowerNet,
        gen_indices: Sequence[int],
        params: Sequence[GeneratorParameters],
        *,
        tol_mvar: float = 1e-4,
        tol_loose_mvar: float = 0.5,
        n_tight: int = 25,
        in_service: bool = True,
        order: int = 1,
        level: int = 0,
        index: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(net, in_service=in_service, order=order, level=level,
                         index=index, **kwargs)
        if len(gen_indices) != len(params):
            raise ValueError("one GeneratorParameters per machine")
        self.gen_indices: List[int] = [int(g) for g in gen_indices]
        self.params: List[GeneratorParameters] = list(params)
        # Tight by default (2026-11-11): with 0.5 Mvar the plant held a machine
        # up to 0.45 Mvar beyond the curve the controllers compute, which made
        # the capability constraint of OFO-SVR fire where the classical scheme
        # is merely saturated (Case 1, SVR- vs OFO-SVR).  After ``n_tight``
        # re-solves within one solve the loose tolerance applies, so a slow
        # fixed point cannot exhaust run_control's iterations.
        self.tol = float(tol_mvar)
        self.tol_loose = float(tol_loose_mvar)
        self.n_tight = int(n_tight)
        self._passes = 0
        #: Limit rewrites that forced a re-solve (diagnostic).
        self.n_resolves = 0

    # ------------------------------------------------------------------
    def _operating_point(self, net: pp.pandapowerNet, g: int) -> Tuple[float, float]:
        """Solved P and terminal V of machine ``g``; the set-points if the
        machine has no finite result (first solve, cleared results)."""
        p = v = float("nan")
        if g in net.res_gen.index:
            p = float(net.res_gen.at[g, "p_mw"])
            v = float(net.res_gen.at[g, "vm_pu"])
        if not np.isfinite(p):
            p = float(net.gen.at[g, "p_mw"])
        if not np.isfinite(v) or v <= 0.0:
            v = float(net.gen.at[g, "vm_pu"])
        return p, v

    def limits(self, net: pp.pandapowerNet) -> Tuple[np.ndarray, np.ndarray]:
        """Capability ``(q_min, q_max)`` [Mvar] of each machine at its
        operating point, in ``gen_indices`` order."""
        lo = np.zeros(len(self.gen_indices))
        hi = np.zeros(len(self.gen_indices))
        for k, (g, gp) in enumerate(zip(self.gen_indices, self.params)):
            lo[k], hi[k] = compute_generator_q_limits(gp, *self._operating_point(net, g))
        return lo, hi

    def _write(self, net: pp.pandapowerNet) -> None:
        lo, hi = self.limits(net)
        for k, g in enumerate(self.gen_indices):
            if bool(net.gen.at[g, "in_service"]):
                net.gen.at[g, "min_q_mvar"] = float(lo[k])
                net.gen.at[g, "max_q_mvar"] = float(hi[k])

    # ------------------------------------------------------------------
    def initialize_control(self, net: pp.pandapowerNet) -> None:
        self._passes = 0
        self._write(net)

    def is_converged(self, net: pp.pandapowerNet) -> bool:
        """Re-solve only where a written limit is stale (off the curve at the
        solved point by more than ``tol_mvar``) and matters: the machine is
        held at it or beyond the current curve.  Once the written limits are
        current the solve is accepted, also a solve run without Q-limit
        enforcement (the post-contingency first attempt of the runner), which
        the limiter cannot change (FIX 2026-11-11: such a solve used to
        exhaust run_control's iterations)."""
        if net.res_gen.empty:
            return True
        tol = self.tol if self._passes < self.n_tight else self.tol_loose
        lo, hi = self.limits(net)
        for k, g in enumerate(self.gen_indices):
            if not bool(net.gen.at[g, "in_service"]) or g not in net.res_gen.index:
                continue
            q = float(net.res_gen.at[g, "q_mvar"])
            if not np.isfinite(q):
                continue
            hi_w = float(net.gen.at[g, "max_q_mvar"])
            lo_w = float(net.gen.at[g, "min_q_mvar"])
            if abs(hi[k] - hi_w) > tol and (q > hi[k] + tol or q >= hi_w - _CLAMP_MVAR):
                return False
            if abs(lo[k] - lo_w) > tol and (q < lo[k] - tol or q <= lo_w + _CLAMP_MVAR):
                return False
        return True

    def control_step(self, net: pp.pandapowerNet) -> None:
        self._write(net)
        self._passes += 1
        self.n_resolves += 1

    def held(self, net: pp.pandapowerNet, gen_indices: Sequence[int]) -> np.ndarray:
        """Per machine of ``gen_indices``: +1 held at the OEL, -1 at the UEL,
        0 free or not limited by this controller."""
        mine = set(self.gen_indices)
        out = np.zeros(len(gen_indices), dtype=np.int8)
        for k, g in enumerate(gen_indices):
            g = int(g)
            if (g not in mine or not bool(net.gen.at[g, "in_service"])
                    or g not in net.res_gen.index):
                continue
            q = float(net.res_gen.at[g, "q_mvar"])
            if abs(q - float(net.gen.at[g, "max_q_mvar"])) <= _CLAMP_MVAR:
                out[k] = 1
            elif abs(q - float(net.gen.at[g, "min_q_mvar"])) <= _CLAMP_MVAR:
                out[k] = -1
        return out


def install_gen_capability_limits(
    net: pp.pandapowerNet, *, tol_mvar: float = 1e-4,
) -> Optional[GenCapabilityLimit]:
    """Attach one :class:`GenCapabilityLimit` for every machine except the
    reference machine and the temporary initialisation units, and write their
    limits at the present operating point.  Returns the controller, or None if
    the net has no such machine."""
    names = net.gen["name"].astype(str) if "name" in net.gen.columns else None
    slack = (net.gen["slack"].astype(bool) if "slack" in net.gen.columns
             else np.zeros(len(net.gen), dtype=bool))
    gens = [int(g) for g in net.gen.index
            if not bool(slack.at[g])
            and not (names is not None and names.at[g].startswith("_TEMP_INIT"))]
    if not gens:
        return None
    params = []
    for g in gens:
        gen_type = net.gen.at[g, "type"] if "type" in net.gen.columns else ""
        params.append(generator_parameters_for_type(
            gen_type, float(net.gen.at[g, "sn_mva"]), float(net.gen.at[g, "max_p_mw"])))
    ctrl = GenCapabilityLimit(net, gens, params, tol_mvar=tol_mvar)
    ctrl._write(net)
    return ctrl
