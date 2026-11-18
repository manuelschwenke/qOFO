"""
K3-TERT: reproduction check of K0 (= E2/R2 at g_res = 0) against the Ch 10 dip27 runs of record.

Compares, record by record, the machine reactive powers (``zone_q_gen``) and the measured TS voltage
statistics of a new run with the view ``Z:/Python_Projekte/qOFO/results/ch_11_case2_multisystem/ref/_views/
2026-11-12_v5rb_E2_dip27`` (OFO+: run 0005 of ``_r2_dip27``; OFO: run 0001, identical to 7e-10 pu).

Usage::

    python -m experiments.ch_11_case2_multisystem.ref.k3_tert_repro NEW_RUN_DIR [--ref VIEW_DIR]

Author: Manuel Schwenke / Claude Code (2026-11-18)
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

REF_VIEW = Path(r"Z:\Python_Projekte\qOFO\results\ch_11_case2_multisystem\ref\_views\2026-11-12_v5rb_E2_dip27")


def _load(p: Path) -> list:
    with open(p, "rb") as fh:
        return pickle.load(fh)


def compare(a: list, b: list) -> dict:
    n = min(len(a), len(b))
    dq, dv = 0.0, 0.0
    for ra, rb in zip(a[:n], b[:n]):
        for z in ra.zone_q_gen:
            qa = np.asarray(ra.zone_q_gen[z], float)
            qb = np.asarray(rb.zone_q_gen.get(z, np.full(qa.shape, np.nan)), float)
            if qa.shape == qb.shape:
                dq = max(dq, float(np.nanmax(np.abs(qa - qb))) if qa.size else 0.0)
        for z, va in getattr(ra, "zone_v_meas_mean", {}).items():
            vb = getattr(rb, "zone_v_meas_mean", {}).get(z)
            if vb is not None:
                dv = max(dv, abs(float(va) - float(vb)))
    return dict(n_new=len(a), n_ref=len(b), max_dq_gen_mvar=dq, max_dv_mean_pu=dv)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ref", default=str(REF_VIEW))
    a = ap.parse_args()
    for v in ("O2", "O3"):
        new, ref = Path(a.run) / v / "log.pkl", Path(a.ref) / v / "log.pkl"
        if not new.exists():
            print(v, "missing in new run")
            continue
        print(v, compare(_load(new), _load(ref)))


if __name__ == "__main__":
    main()
