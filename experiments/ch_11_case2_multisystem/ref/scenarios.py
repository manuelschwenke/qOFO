"""
experiments/ch_11_case2_multisystem/ref/scenarios.py
====================================================

Candidate disturbance schedules for the reference run of Case 2
(``ch:case3:nominal``) on the reference period (5 Jan 2016 from 08:00).

**Scenario A is the reference scenario (author decision 2026-10-27)**, chosen
after the screening of A/B/C with L2 and O2 (daily log 2026-10-27e): G4 out
(area 3), 250 Mvar connected at bus 12 (area 2), tie line 17-27 out (areas 1/3)
-- every area hit by one event; with L2 area 2 leaves [0.95, 1.05] pu 67 % of
the time.  It replaces the six events of ``tab:setup:reference:events``
(the author asked for a challenging but not unrealistic scenario: one generator
outage, one line trip and one load step-in).  B and C are kept as the screened
alternatives.  Each candidate places every event strictly
between two transmission dispatches (author decision 2026-10-27), at different
offsets, so the sub-transmission layer acts on the old set-point until the
next dispatch.

Element indices (pandapower, from ``run_mc.enumerate_elements`` and the fixed
zone partition): machines G4 = 2 (area 3), G3 = 1 (area 2); lines 25 = 17-27
(tie, areas 1/3), 7 = 4-14 (area 2), 14 = 9-39 (tie, areas 2/1, to the G1
equivalent); load buses 11 = IEEE 12, 7 = IEEE 8,
3 = IEEE 4 (area 2).

Author: Manuel Schwenke / Claude Code (2026-10-27)
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from experiments.helpers.records import ContingencyEvent

T_TS = 180.0
#: Simulation step (``dt_s``).  The runner fires an event only at a step whose
#: time equals the event time (``multi_tso_dso``), so an event off this grid
#: never fires -- F's second step at 271:10 did not (runs 0020/0021).
DT_S = 20.0


def _at(minute: int, offset_s: float) -> float:
    t = 60.0 * minute + float(offset_s)
    phase = t % T_TS
    if not 0.0 < phase < T_TS:
        raise ValueError(f"event at {t} s lies on a dispatch instant")
    if t % DT_S != 0.0:
        raise ValueError(f"event at {t} s lies off the {DT_S:g}-s step grid and would never fire")
    return t


def _gen(i: int, t: float, action: str = "trip") -> ContingencyEvent:
    return ContingencyEvent(minute=0, time_s=t, element_type="gen",
                            element_index=i, action=action)


def _line(i: int, t: float, action: str = "trip") -> ContingencyEvent:
    return ContingencyEvent(minute=0, time_s=t, element_type="line",
                            element_index=i, action=action)


def _load(bus: int, q: float, t: float, action: str = "connect") -> ContingencyEvent:
    return ContingencyEvent(minute=0, time_s=t, element_type="load", bus=bus,
                            p_mw=0.0, q_mvar=q, action=action)


#: Candidate schedules; one generator outage, one line trip, one load step-in
#: each, staggered by 90 min, persisting to the end of the horizon.
SCENARIOS: Dict[str, Dict[str, object]] = {
    "A": dict(
        title="REFERENCE: G4 out (area 3), 250 Mvar at bus 12 (area 2), tie 17-27 out",
        events=lambda: [_gen(2, _at(30, 40)), _load(11, 250.0, _at(120, 100)),
                        _line(25, _at(210, 140))]),
    # Case 1 reference run R1 with the plant OEL (author 2026-11-11: "if the
    # reactive load is too big in R1, we can also go down to 150 Mvar or 200
    # Mvar"): A with 200 Mvar.  At 250 Mvar the OEL holds G3 and OFO leaves
    # the solvable region three minutes after the step (plant re-solves in 6
    # of 8 steps, the guard's copy unsolvable); at 200 Mvar it runs through
    # (qOFO daily log 2026-11-11e).
    "A200": dict(
        title="R1: G4 out (area 3), 200 Mvar at bus 12 (area 2), tie 17-27 out",
        events=lambda: [_gen(2, _at(30, 40)), _load(11, 200.0, _at(120, 100)),
                        _line(25, _at(210, 140))]),
    # Case 1 R1 for the equivalence (author 2026-11-11: a run in which the
    # constraints are active only in a small region at the end): 180 min from
    # 08:00, G4 out at 30:40, 200 Mvar at bus 12 at 152:20 (140 s after a
    # dispatch), no tie trip.  ``config`` pins the unit commitment to the 6-h
    # window of R1/R2 from 08:00, so the shorter run keeps the same committed
    # machines (a commitment over the run's own horizon differs).
    "A180": dict(
        title="R1 (equivalence): G4 out (area 3), 200 Mvar at bus 12 (area 2) at 152:20, 180 min",
        events=lambda: [_gen(2, _at(30, 40)), _load(11, 200.0, _at(150, 140))],
        config=dict(unit_commitment_window_s=21600.0)),
    "B": dict(
        title="area-2 stress: G3 out, line 4-14 out, 250 Mvar at bus 8",
        events=lambda: [_gen(1, _at(30, 40)), _line(7, _at(120, 100)),
                        _load(7, 250.0, _at(210, 140))]),
    # Declared 2026-10-30 before any run (docs/analysis/
    # 2026-10-30_scenarios_B_D_declaration.md): B with the load moved by the
    # location rule to IEEE 4 (load bus 3) -- no MSC, no TS tap at the bus,
    # area 2's machine out.  Reported together with B, whatever the outcome.
    "D": dict(
        title="area-2 Q-scarce, rule bus: G3 out, line 4-14 out, 250 Mvar at bus 4",
        events=lambda: [_gen(1, _at(30, 40)), _line(7, _at(120, 100)),
                        _load(3, 250.0, _at(210, 140))]),
    # Declared 2026-10-30 before any run (docs/analysis/
    # 2026-10-30_scenario_E_declaration.md): D with the tie to G1 (line 9-39)
    # instead of 4-14, and a deficit beyond area 2's own TS resources -- with
    # their raising limits the area-2 level stays 27 mpu below 1.03 pu (plant
    # bound), restorable with 13 % of the STS DER capability.
    "E": dict(
        title="area-2 Q-scarce beyond own TS resources: G3 out, line 9-39 out, "
              "600 Mvar at bus 4",
        events=lambda: [_gen(1, _at(30, 40)), _line(14, _at(120, 100)),
                        _load(3, 600.0, _at(210, 140))]),
    # Declared 2026-11-05 before any run (docs/analysis/
    # 2026-11-05_scenario_F_declaration.md; author: "two subsequent 400 Mvar
    # steps", "a scenario where we see a huge difference and really need sts
    # resources"): E's first two events, then two 400 Mvar steps -- IEEE 4 (the
    # location rule) and IEEE 8 (B's load bus) -- 59 min apart.  After the first
    # step area 2's own TS resources still restore the level (bound +12 mpu);
    # after the second they leave it 90 mpu low, and restoring it takes ~55 % of
    # the area-2 STS DER capability.  Two load buses, because connect events with
    # equal (bus, P, Q) share one dormant load (contingency.py).  FM: the same with
    # 2 x 350 Mvar, declared as F's fallback (~41 %).  Step 2 moved from 271:10
    # (off the 20-s step grid, never fired in runs 0020/0021) to 271:00
    # (amendment 2026-11-06 in the declaration).
    "F": dict(
        title="area-2 deficit far beyond own TS resources: G3 out, line 9-39 out, "
              "400 Mvar at bus 4, then 400 Mvar at bus 8",
        events=lambda: [_gen(1, _at(30, 40)), _line(14, _at(120, 100)),
                        _load(3, 400.0, _at(210, 140)), _load(7, 400.0, _at(270, 60))]),
    "FM": dict(
        title="F's fallback: G3 out, line 9-39 out, 350 Mvar at bus 4, then 350 Mvar at bus 8",
        events=lambda: [_gen(1, _at(30, 40)), _line(14, _at(120, 100)),
                        _load(3, 350.0, _at(210, 140)), _load(7, 350.0, _at(270, 60))]),
    # Declared 2026-11-06 before any run (docs/analysis/2026-11-06_scenario_E2_
    # declaration.md; author: "with 9-39 in operation, and maybe G3 and load step
    # overlapping, then G3 coming back, then a line drop later"): E without the
    # 9-39 opening, which raised the controllers' mismatch loop gain most (CEN
    # 3.1 at its former cap), and at most two disturbances at a time.  The line
    # (3-4, line 4) is the area-2 line or tie other than 9-39 whose opening leaves
    # the largest area-2 deficit at the TS-a2 bound, with every controller's
    # mismatch loop gain < 2 and the frozen-control minimum >= 0.90 pu.
    "E2": dict(
        title="area-2 Q-scarce without 9-39: G3 out, 600 Mvar at bus 4, G3 back, "
              "line 3-4 out",
        events=lambda: [_gen(1, _at(30, 40)), _load(3, 600.0, _at(90, 100)),
                        _gen(1, _at(150, 140), "restore"), _line(4, _at(240, 60))]),
    # K3-TERT stress candidates (Ch 11 ch:case_sts:tertiary; author 2026-11-18: "only on particular,
    # very stressed situations", "Yes, screen K1-K3"). Declared before any run in
    # Z:/Python_Projekte/qOFO/docs/architecture/2026-11-18_ch11_k3_tert_design.md (revision 2, sec. 4.1).
    # Of all existing OFO/OFO+ runs only E2 (R2) under OFO drives a machine to its limit (G3); under OFO+
    # the STSs carry area 2. K1/K2 take the STS / TS-IBG capability away by the start time, K3 moves the
    # E2 pattern into area 3 (G4, G7, W3, STS 4). Same timing as E2. Fallback declared before the
    # screen: if a candidate fails at g_res = 0, its load step is cut to 400 Mvar (the *_400 entries).
    "TERT_K1": dict(
        title="K3-TERT K1: E2's events from the W5 start (3 Feb 20:00, no IBG reactive capability)",
        start="2016-02-03T20:00:00",
        events=lambda: SCENARIOS["E2"]["events"]()),
    "TERT_K2": dict(
        title="K3-TERT K2: E2's events from the W4 start (26 Nov 10:00, no TS-IBG capability, STS 888 Mvar)",
        start="2016-11-26T10:00:00",
        events=lambda: SCENARIOS["E2"]["events"]()),
    # K3: G4 = gen 2; IEEE 15 = bus 14 (area 3, MC load bus); line 18 = tie 14-15 (areas 2/3, MC line).
    # E2 opened 3-4, cutting the neighbours' feed of its load bus; K3 cuts the area-2 feed of bus 15, so
    # the deficit must come from inside area 3.
    "TERT_K3": dict(
        title="K3-TERT K3: area-3 analogue of E2: G4 out, 600 Mvar at bus 15, G4 back, tie 14-15 out",
        events=lambda: [_gen(2, _at(30, 40)), _load(14, 600.0, _at(90, 100)),
                        _gen(2, _at(150, 140), "restore"), _line(18, _at(240, 60))]),
    "TERT_K1_400": dict(
        title="K3-TERT K1 fallback: as K1 with 400 Mvar at bus 4",
        start="2016-02-03T20:00:00",
        events=lambda: [_gen(1, _at(30, 40)), _load(3, 400.0, _at(90, 100)),
                        _gen(1, _at(150, 140), "restore"), _line(4, _at(240, 60))]),
    "TERT_K2_400": dict(
        title="K3-TERT K2 fallback: as K2 with 400 Mvar at bus 4",
        start="2016-11-26T10:00:00",
        events=lambda: [_gen(1, _at(30, 40)), _load(3, 400.0, _at(90, 100)),
                        _gen(1, _at(150, 140), "restore"), _line(4, _at(240, 60))]),
    "TERT_K3_400": dict(
        title="K3-TERT K3 fallback: as K3 with 400 Mvar at bus 15",
        events=lambda: [_gen(2, _at(30, 40)), _load(14, 400.0, _at(90, 100)),
                        _gen(2, _at(150, 140), "restore"), _line(18, _at(240, 60))]),
    # K3-TERT under-excited candidates (author 2026-11-18: "the opposite direction, too high network
    # voltages, and the need for under excited behaviour of SGs"; "do the screen", 2026-11-18): mirror
    # images of E2 / K3 with a capacitive surplus (-600 Mvar connected) instead of the inductive load,
    # declared before any run; same selection rule (|r| >= 0.95 for >= 15 min) and fallback (-400 Mvar,
    # *_400 entries) as K1-K3. U3 is void (G3 off-line at W6, dev run 0013). Night start =
    # the most under-excited MC window episode (20261067, 11 Aug 2016 03:15, undisturbed, G10 r -0.70 for
    # 69 min under OFO and OFO+); day start = W6 (18 Jul 14:00, high export, voltage-rise corner).
    "TERT_U1": dict(
        title="K3-TERT U1: mirror of E2 at a light-load night (11 Aug 03:15): G3 out, -600 Mvar at bus 4, "
              "G3 back, line 3-4 out",
        start="2016-08-11T03:15:00",
        events=lambda: [_gen(1, _at(30, 40)), _load(3, -600.0, _at(90, 100)),
                        _gen(1, _at(150, 140), "restore"), _line(4, _at(240, 60))]),
    "TERT_U2": dict(
        title="K3-TERT U2: mirror of K3 at a light-load night (11 Aug 03:15): G4 out, -600 Mvar at bus 15, "
              "G4 back, tie 14-15 out",
        start="2016-08-11T03:15:00",
        events=lambda: [_gen(2, _at(30, 40)), _load(14, -600.0, _at(90, 100)),
                        _gen(2, _at(150, 140), "restore"), _line(18, _at(240, 60))]),
    # Area-3 under-excited candidates (author 2026-11-19: "shouldn't we also have a under-excited case for area 3
    # then?", "yes, but run on e5power, and take 30 cores there"). Declared before any run; same selection rule
    # (|r| >= 0.95 for >= 15 min under OFO or OFO+). U2 (-600 Mvar at bus 15) did not bind: under OFO G4 -0.65,
    # G7 -0.37, most of the surplus went to area 2 over the tie 14-15 until it opened. U4 scales the surplus by
    # 1.5; U5 places it at the area-3 hub (IEEE 16 = bus 15, MC load bus) and opens the other area-2 tie 16-17
    # (line 20, MC line). No fallback: a candidate that fails at g_res = 0 is dropped.
    "TERT_U4": dict(
        title="K3-TERT U4: as U2 with -900 Mvar at bus 15 (11 Aug 03:15)",
        start="2016-08-11T03:15:00",
        events=lambda: [_gen(2, _at(30, 40)), _load(14, -900.0, _at(90, 100)),
                        _gen(2, _at(150, 140), "restore"), _line(18, _at(240, 60))]),
    "TERT_U5": dict(
        title="K3-TERT U5: G4 out, -600 Mvar at bus 16, G4 back, tie 16-17 out (11 Aug 03:15)",
        start="2016-08-11T03:15:00",
        events=lambda: [_gen(2, _at(30, 40)), _load(15, -600.0, _at(90, 100)),
                        _gen(2, _at(150, 140), "restore"), _line(20, _at(240, 60))]),
    "TERT_U1_400": dict(
        title="K3-TERT U1 fallback: as U1 with -400 Mvar at bus 4",
        start="2016-08-11T03:15:00",
        events=lambda: [_gen(1, _at(30, 40)), _load(3, -400.0, _at(90, 100)),
                        _gen(1, _at(150, 140), "restore"), _line(4, _at(240, 60))]),
    "TERT_U2_400": dict(
        title="K3-TERT U2 fallback: as U2 with -400 Mvar at bus 15",
        start="2016-08-11T03:15:00",
        events=lambda: [_gen(2, _at(30, 40)), _load(14, -400.0, _at(90, 100)),
                        _gen(2, _at(150, 140), "restore"), _line(18, _at(240, 60))]),
    "TERT_U3": dict(
        title="K3-TERT U3: mirror of E2 at W6 (18 Jul 14:00): G3 out, -600 Mvar at bus 4, G3 back, line 3-4 out",
        start="2016-07-18T14:00:00",
        events=lambda: [_gen(1, _at(30, 40)), _load(3, -600.0, _at(90, 100)),
                        _gen(1, _at(150, 140), "restore"), _line(4, _at(240, 60))]),
    # Period II of ch:case3:nominal (author decision 2026-11-07: "6. Nov 08:00"):
    # profile drift without disturbances, for the actuator time series.  Rule
    # (applied to the exogenous profiles only, before any run; thesis repo
    # 00_daily_log/2026-11-07_ch10_two_reference_periods_plan.md, section 3):
    # 6-h windows starting at a full hour 05:00-14:00, outside the W1-W6 days
    # and the step-test OP days, STS export <= 1300 MW, ranked by percentile
    # ranks of the "up-and-down" (smaller of largest rise and largest fall) of
    # TS wind and STS DER (weight 2), STS net exchange, residual load, STS PV
    # (1), and TS load range and total variation of TS wind and STS DER (0.5).
    # 6 Nov 08:00 ranks 1 of 3132.  First run: the LOC check (L2, no events).
    "P2": dict(
        title="Period II: profile drift (6 Nov 2016 08:00), no disturbances",
        start="2016-11-06T08:00:00",
        events=lambda: []),
    # PROPOSED 2026-11-07, not run: P2 with one load ramp in area 2 at IEEE 12
    # (pp bus 11, the step tests' area-2 ramp bus), +200 MW / +100 Mvar, up
    # 110 -> 140 min, held to 170 min, down to 200 min -- inside the renewable
    # trough of the period, so that the response can be attributed to it.
    "P2R": dict(
        title="Period II with a load ramp: 6 Nov 2016 08:00, +200 MW / +100 Mvar "
              "at bus 12, 110-200 min",
        start="2016-11-06T08:00:00",
        events=lambda: [],
        ramps=lambda: [dict(kind="bus", bus=11, p_mw=200.0, q_mvar=100.0,
                            t0_s=110 * 60.0, ramp_s=30 * 60.0, hold_s=30 * 60.0,
                            down=True)]),
    # Added 2026-11-08: two independent +300 MW / +300 Mvar ramps at B03
    # (pandapower bus 2) and B05 (pandapower bus 4), using P2R's original
    # 110-140 min rise, 140-170 min hold, and 170-200 min return to baseline.
    # (Author's entry in ref/ref_from_server/ref/scenarios.py, run 0001 of
    # 2026-11-08 = tab:case3:r3:b03b05; ported verbatim 2026-11-09 so that the
    # canonical runner reproduces it.)
    "P2R_B03B05": dict(
        title="Period II with two load ramps: 6 Nov 2016 08:00, +300 MW / +300 Mvar each at B03 and B05",
        start="2016-11-06T08:00:00",
        events=lambda: [],
        ramps=lambda: [
            dict(kind="bus", bus=2, p_mw=300.0, q_mvar=300.0,
                 t0_s=110 * 60.0, ramp_s=30 * 60.0, hold_s=30 * 60.0,
                 down=True),
            dict(kind="bus", bus=4, p_mw=300.0, q_mvar=300.0,
                 t0_s=110 * 60.0, ramp_s=30 * 60.0, hold_s=30 * 60.0,
                 down=True),
        ]),
    # ADDED 2026-11-11 (author): R3 with two smaller, distributed load ramps, one per area with
    # STSs: IEEE bus 3 (pp 2, area 2) and IEEE bus 15 (pp 14, area 3), +200 MW / +100 Mvar each
    # (the size of P2R's bus-12 ramp), same timing as P2R. Replaces P2R_B03B05 (+300 MW / +300 Mvar
    # at B03 and B05, both area 2) as R3: its voltages showed a sawtooth of ~4 mpu per dispatch
    # interval in area 2 while the 600 Mvar ramped (thesis 00_daily_log/2026-11-11_ch10_vband_vbox.md).
    "P2R_B03B15": dict(
        title="Period II with two load ramps: 6 Nov 2016 08:00, +200 MW / +100 Mvar each at B03 "
              "(area 2) and B15 (area 3)",
        start="2016-11-06T08:00:00",
        events=lambda: [],
        ramps=lambda: [
            dict(kind="bus", bus=2, p_mw=200.0, q_mvar=100.0,
                 t0_s=110 * 60.0, ramp_s=30 * 60.0, hold_s=30 * 60.0,
                 down=True),
            dict(kind="bus", bus=14, p_mw=200.0, q_mvar=100.0,
                 t0_s=110 * 60.0, ramp_s=30 * 60.0, hold_s=30 * 60.0,
                 down=True),
        ]),
    "P2R_B03B15_L": dict(
        title="Period II with two long load ramps: 6 Nov 2016 08:00, +300 MW / +150 Mvar each at "
              "B03 (area 2) and B15 (area 3), up 60-120 min, held to 180, down by 240",
        start="2016-11-06T08:00:00",
        events=lambda: [],
        ramps=lambda: [
            dict(kind="bus", bus=2, p_mw=300.0, q_mvar=150.0,
                 t0_s=60 * 60.0, ramp_s=60 * 60.0, hold_s=60 * 60.0,
                 down=True),
            dict(kind="bus", bus=14, p_mw=300.0, q_mvar=150.0,
                 t0_s=60 * 60.0, ramp_s=60 * 60.0, hold_s=60 * 60.0,
                 down=True),
        ]),
    # ADDED 2026-11-12 (author: "Run 200 Mvar"): R3 (P2R_B03B15_L) plus 200 Mvar connected at
    # IEEE 4 (pp bus 3, area 2, no MSC, no TS tap) at 271:00 (phase 60 s), run to 360 min, so
    # that the STS couplers show some activity.  Identical to the entries in qOFO_rerun_r3b and
    # qOFO_rerun_cen_r3b (thesis 00_daily_log/2026-11-12_ch10_r3_event_screening.md); here for
    # the S2/O3 rerun with the coupler dip hold.
    "P2R_B03B15_L_Q4S": dict(
        title="R3 + 200 Mvar connected at IEEE 4 (area 2, no MSC, no TS tap) at 271:00, 360 min",
        start="2016-11-06T08:00:00",
        events=lambda: [_load(3, 200.0, _at(270, 60))],
        ramps=lambda: SCENARIOS["P2R_B03B15_L"]["ramps"]()),
    # ADDED 2026-11-12 (author: "Screen 300 Mvar"): as P2R_B03B15_L_Q4S with 300 Mvar, so that the
    # coupler dip hold (20 mpu per STS step) fires at STS 1-3; 200 Mvar gave only 16-22 mpu.
    "P2R_B03B15_L_Q4M": dict(
        title="R3 + 300 Mvar connected at IEEE 4 (area 2, no MSC, no TS tap) at 271:00, 360 min",
        start="2016-11-06T08:00:00",
        events=lambda: [_load(3, 300.0, _at(270, 60))],
        ramps=lambda: SCENARIOS["P2R_B03B15_L"]["ramps"]()),
    # Renewable-dominated period under unit commitment (author decision
    # 2026-10-31): the earliest 6-h window of the profile year, outside the
    # excluded days, starting at a full hour between 06:00 and 12:00, in which
    # a single synchronous machine is committed (G10, hydro; G1 equivalent
    # aside).  A's and E's schedules on that period; an outage of a machine
    # that is not committed changes nothing.
    "RA": dict(
        title="renewable-dominated (one machine committed), A's events",
        start="2016-03-13T09:00:00",
        events=lambda: [_gen(2, _at(30, 40)), _load(11, 250.0, _at(120, 100)),
                        _line(25, _at(210, 140))]),
    "RE": dict(
        title="renewable-dominated (one machine committed), E's events",
        start="2016-03-13T09:00:00",
        events=lambda: [_gen(1, _at(30, 40)), _line(14, _at(120, 100)),
                        _load(3, 600.0, _at(210, 140))]),
    # Period with G3 offline (author decision 2026-10-31; rule declared before
    # the search in docs/analysis/2026-10-31_ref_period_G3_offline_declaration.md):
    # the earliest 6-h window outside the excluded days, starting at a full hour
    # between 06:00 and 12:00, with G3 not committed and >= 3 machines
    # committed, that is operable under LOC without events and whose post-event
    # states of A's and E's schedules are solvable.  Selected: 08 Jan 06:00
    # (G10, G9, G4, G7 committed); E's G3 outage is void there.
    "GA": dict(
        title="G3 offline (area 2 without a synchronous machine), A's events",
        start="2016-01-08T06:00:00",
        events=lambda: [_gen(2, _at(30, 40)), _load(11, 250.0, _at(120, 100)),
                        _line(25, _at(210, 140))]),
    "GE": dict(
        title="G3 offline (area 2 without a synchronous machine), E's events",
        start="2016-01-08T06:00:00",
        events=lambda: [_gen(1, _at(30, 40)), _line(14, _at(120, 100)),
                        _load(3, 600.0, _at(210, 140))]),
    "C": dict(
        title="G3 out (area 2), 250 Mvar at bus 12 (area 2), tie 17-27 out",
        events=lambda: [_gen(1, _at(30, 40)), _load(11, 250.0, _at(120, 100)),
                        _line(25, _at(210, 140))]),
    # The six events of tab:setup:reference:events, on the dispatch grid as
    # written in the thesis; kept for comparison only.
    "thesis6": dict(
        title="six thesis events on the dispatch grid (reference only)",
        events=lambda: [
            ContingencyEvent(minute=30, element_type="gen", element_index=2, action="trip"),
            ContingencyEvent(minute=180, element_type="gen", element_index=2, action="restore"),
            _load(11, 250.0, 120 * 60.0), _load(11, 250.0, 330 * 60.0, "trip"),
            ContingencyEvent(minute=210, element_type="line", element_index=25, action="trip"),
            ContingencyEvent(minute=300, element_type="line", element_index=25, action="restore"),
        ]),
}


#: The reference scenario of ch:case3:nominal (author decision 2026-10-27).
REFERENCE = "A"


def events(name: str) -> List[ContingencyEvent]:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; valid: {sorted(SCENARIOS)}")
    return list(SCENARIOS[name]["events"]())


def ramps(name: str) -> List[Dict[str, object]]:
    """Load ramps of the scenario (``MultiTSOConfig.profile_ramps``), or []."""
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; valid: {sorted(SCENARIOS)}")
    f = SCENARIOS[name].get("ramps")
    return [] if f is None else [dict(r) for r in f()]


def start_time(name: str) -> Optional[datetime]:
    """Start of the scenario's period, or None for the reference period."""
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; valid: {sorted(SCENARIOS)}")
    s = SCENARIOS[name].get("start")
    return None if s is None else datetime.fromisoformat(str(s))


def describe(name: str) -> List[str]:
    """Human-readable schedule for README and report."""
    out = []
    for ev in sorted(events(name), key=lambda e: e.effective_time_s):
        t = ev.effective_time_s
        what = (f"{ev.element_type} {ev.element_index}" if ev.element_index >= 0
                else f"load {ev.q_mvar:g} Mvar at bus {ev.bus}")
        out.append(f"{int(t // 60)}:{int(t % 60):02d} {ev.action} {what} "
                   f"(phase {t % T_TS:.0f} s)")
    return out
