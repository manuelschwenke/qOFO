"""
pf/validity_window_20261127.py
==============================
Dynamic validity check of one synced window of the PowerFactory resync
(2026-11-27), in ONE PF process (``GetApplication*`` is once per process).

Run it after ``pf.pf_sync <snap> --phase full``, ``pf.pf_parity <snap>``
(the static gate) and ``pf/pin_profile_sources_to_loadflow.py`` (every load
and DER-P profile source pinned to its load-flow value) for the same window:

1. load flow at the synced point; per-park diagnostic of the stored Q(V)
   anchors against it (``modal_window.diag_before``);
2. re-anchor every QVPRE at the load flow (``modal_window.reanchor``: qset,
   Vanchor, slope and the capability box from the snapshot's op diagram at
   its P), as ``PowerFactoryPlant`` does at init;
3. seed every tap DSL's ``ntapcmd`` with the load-flow tap (:func:`seed_taps`);
4. ComInc and the equilibrium test (``modal_window.check_init``): QVPRE filter
   state on its anchor, ``Qext`` on qset and on the park's load-flow Q;
5. 60 s flat RMS run with no event (``screening.cmd_flat``): every monitored
   bus voltage must drift less than ``FLAT_DRIFT_TOL`` (1e-4 pu);
6. the same flat run with every governor's Pmax raised by ``--gov-margin``
   (restored afterwards), which separates the governor-limit discrepancy of
   the QSS sharing law from any other model mismatch.

The QVPRE re-anchoring stays in the project copy (the plant and the modal
window re-anchor per window anyway).

Usage::

    python -m pf.validity_window_20261127 --window W1 \
        --snapshot export/snapshots_2026-11-27/full_W1_20160105-0800_runner.json \
        --project "qOFO\\IEEE39_qOFO_resync_20261127"

Author: Manuel Schwenke / Claude Code (2026-11-27)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pf.modal_window import (  # noqa: E402
    check_init, diag_before, harvest, reanchor, resolve_parks, run_ldf,
)
from pf.screening import RMS_STUDY_CASE, ScreeningContext, cmd_flat  # noqa: E402
from pf.session import connect, get_all  # noqa: E402
from pf.tap_ctrl import seed_ntapcmd_from_loadflow as seed_taps  # noqa: E402,F401


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--gov-margin", type=float, default=0.03,
                    help="second flat run with governor Pmax raised by this (pu); 0 = skip")
    args = ap.parse_args(argv)

    doc = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    out_dir = (Path(__file__).resolve().parents[1] / "results" / "pf_resync_2026-11-27"
               / args.window / datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    app = connect(args.project, study_case=RMS_STUDY_CASE)
    parks = resolve_parks(app, doc)
    run_ldf(app)
    harvest(parks)
    _rows, diag = diag_before(parks)
    anch = reanchor(parks)
    taps = seed_taps(app)
    taps_moved = [r for r in taps if r[1] is not None and abs(r[1] - r[2]) > 1e-9]
    print(f"[taps] {len(taps)} tap DSLs, {len(taps_moved)} re-seeded: {taps_moved}")

    ctx = ScreeningContext(app)
    ctx.initialise()
    init = check_init(app, parks)
    rc_flat = cmd_flat(ctx, out_dir, duration=args.duration)

    # Second flat run with every governor's Pmax raised by --gov-margin.  The
    # QSS plant shares the slack imbalance over the machines (distributed
    # slack, eq. setup:sharing) without governor limits; the merit-order
    # dispatch puts committed machines at P_n = 0.85 S_n, so the sharing pushes
    # them above the IEEEG1/G3 limit (Pmax = 1.0 pu on P_n), which the RMS
    # governors enforce.  This run separates that discrepancy from any other.
    gov_rc, gov_restored = None, None
    if args.gov_margin > 0:
        govs = [d for d in get_all(app, "ElmDsl")
                if getattr(d.GetAttribute("typ_id"), "loc_name", "").startswith("gov_IEEEG")]
        orig = {g.GetFullName(): float(g.GetAttribute("Pmax")) for g in govs}
        try:
            for g in govs:
                g.SetAttribute("Pmax", orig[g.GetFullName()] + args.gov_margin)
            sub = out_dir / "gov_margin"
            sub.mkdir(exist_ok=True)
            gov_rc = cmd_flat(ctx, sub, duration=args.duration)
        finally:
            for g in govs:
                g.SetAttribute("Pmax", orig[g.GetFullName()])
            gov_restored = all(abs(float(g.GetAttribute("Pmax")) - orig[g.GetFullName()]) < 1e-12
                               for g in govs)

    report = {"window": args.window, "snapshot": args.snapshot, "project": args.project,
              "n_parks": len(parks), "anchors_before": diag, "reanchor": anch,
              "taps_reseeded": taps_moved,
              "taps_without_dsl": [r[0] for r in taps if r[1] is None],
              "init": init, "flat_rc": rc_flat,
              "gov_margin": args.gov_margin, "flat_gov_margin_rc": gov_rc,
              "gov_pmax_restored": gov_restored, "out_dir": str(out_dir)}
    (out_dir / "validity.json").write_text(json.dumps(report, indent=1, default=str),
                                           encoding="utf-8")
    print(json.dumps(report, indent=1, default=str))
    return rc_flat


if __name__ == "__main__":
    raise SystemExit(main())
