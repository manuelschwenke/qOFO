# -*- coding: utf-8 -*-
"""K3-COST task design (experiments/ch_12_case3_sts_support/k3_cost.py); no simulation."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from experiments.ch_12_case3_sts_support import k3_cap as cap
from experiments.ch_12_case3_sts_support import k3_cost as kc


def _op(window: str, path: str = "X:/nowhere/op.pkl", dmin=(-30.0, -20.0, -30.0),
        dmax=(22.0, 32.0, 23.0)) -> dict:
    return dict(window=window, sts_id="DSO_2", path=path, q_iface=[0.0, 0.0, 0.0],
                cair_dmin=list(dmin), cair_dmax=list(dmax))


OPS = {"W5": _op("W5"), "W6": _op("W6", dmin=(-57.0, -145.0, -108.0), dmax=(36.0, 106.0, 85.0))}


def test_full_design_count_and_keys():
    tasks = kc.build_tasks(OPS)
    assert len(tasks) == 2 * 8 * (1 + 3 * 6) == 304
    keys = [kc._key(t) for t in tasks]
    assert len(set(keys)) == len(keys)
    zeros = Counter((t["op"], t["shift"], t["taps"]) for t in tasks if t["direction"] == "zero")
    assert len(zeros) == 16 and set(zeros.values()) == {1}


def test_blocks_shift_vectors_and_tap_policies():
    b = {(s, t): v for s, v, t in kc.blocks(3)}
    assert b[("c-0.02", "frozen")] == [-0.02] * 3
    assert b[("c+0.00", "enabled")] == [0.0] * 3
    assert b[("u1", "enabled")] == [0.02, 0.0, -0.02]
    assert b[("u2", "enabled")] == [-0.02, 0.02, 0.0]
    assert ("u1", "frozen") not in b and ("u2", "frozen") not in b
    with pytest.raises(ValueError):
        kc.blocks(2)


def test_shift_zero_enabled_equals_k3_cap_requests():
    """Same (OP, direction, eta, seed offset) as K3-CAP, so --check-cap can match them."""
    mine = {(t["op"], t["direction"], t["eta"], t["seed_k"]) for t in kc.build_tasks(OPS)
            if t["shift"] == "c+0.00" and t["taps"] == "enabled" and t["direction"] != "zero"}
    theirs = {(t["op"], t["direction"], t["eta"], t["seed_k"])
              for t in cap.build_tasks({w: dict(o) for w, o in OPS.items()})
              if t["direction"] in kc.DIRECTIONS}
    assert mine == theirs and len(mine) == 2 * 3 * 6


def test_development_filters():
    tasks = kc.build_tasks(OPS, windows=["W6"], directions=["common+"],
                           only_blocks=["c+0.02:frozen", "u1:enabled"], fractions=[1.0])
    assert [(t["shift"], t["taps"], t["direction"]) for t in tasks] == [
        ("c+0.02", "frozen", "zero"), ("c+0.02", "frozen", "common+"),
        ("u1", "enabled", "zero"), ("u1", "enabled", "common+")]
    edge = cap.declared_edge(np.ones(3), OPS["W6"]["cair_dmin"], OPS["W6"]["cair_dmax"])
    assert tasks[1]["eta"] == pytest.approx(round(edge, 3))


def test_resolve_paths_falls_back_next_to_ops(tmp_path: Path):
    (tmp_path / "W5_DSO_2.pkl").write_bytes(b"")
    ops = {"W5": _op("W5", path=r"F:\elsewhere\0004_x\W5_DSO_2.pkl"),
           "W6": _op("W6", path=str(tmp_path / "W6_missing.pkl"))}
    p = tmp_path / "ops.json"
    p.write_text(json.dumps(ops), encoding="utf-8")
    got = kc.resolve_paths(ops, p)
    assert got["W5"]["path"] == str(tmp_path.resolve() / "W5_DSO_2.pkl")
    assert got["W5"]["path_captured"] == r"F:\elsewhere\0004_x\W5_DSO_2.pkl"
    assert got["W6"]["path"] == str(tmp_path / "W6_missing.pkl")   # nothing to fall back to
