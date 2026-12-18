"""K3-SWP2 Layer B without simulation: requests from a Layer A table and the
classification of the limits active at the end of a request."""
import json

import pytest

from experiments.ch_12_case3_sts_support import k3_swp2_real as kb


def _cap(tmp_path, variant, positions, rows):
    (tmp_path / "cap").mkdir(exist_ok=True)
    d = dict(status="done", variant=variant, positions=positions, envelope={"12": [-10.0, 12.0]},
             band=[0.92, 1.08], rows=rows)
    (tmp_path / "cap" / f"{variant}__{kb.WINDOW}.json").write_text(json.dumps(d), "utf-8")


def test_request_tasks(tmp_path):
    rows = [dict(kind="E1", sign=1, j=None, transformer=None, value=60.0, dq=[10.0, 30.0, 20.0]),
            dict(kind="E2", sign=-1, j=1, transformer=2, value=-40.0, dq=[0.0, -40.0, 0.0]),
            dict(kind="E3", sign=1, j=0, transformer=1, value=25.0, dq=[25.0, 0.0, 0.0]),
            dict(kind="E2", sign=1, j=0, transformer=1, value=None, dq=None)]
    _cap(tmp_path, "ref", [0, 1, 2], rows)
    t = kb.request_tasks(tmp_path, ["ref"])
    # E1 and the one solved E2, taps enabled and held for ref, three fractions each; E3 is not requested
    assert len(t) == 2 * 2 * len(kb.FRACTIONS)
    e1 = [x for x in t if x["direction"] == "E1+" and x["taps"] == "enabled" and x["fraction"] == 0.5][0]
    assert e1["dq"] == [5.0, 15.0, 10.0]
    e2 = [x for x in t if x["direction"] == "E2T2-" and x["taps"] == "held" and x["fraction"] == 1.1][0]
    assert e2["dq"] == pytest.approx([0.0, -44.0, 0.0])


def test_active_limits():
    res = dict(rows=[dict(der_q=[11.95], vm_mon=[1.0, 1.0797], line_loading=[50.0], trafo3w_loading=[99.8])],
               der_indices=[12])
    act = kb._active(res, {"12": [-10.0, 12.0]}, (0.92, 1.08))
    assert act == ["ibg12:max", "vmon1", "winding0"]
    res["rows"][0].update(der_q=[0.0], vm_mon=[1.0, 1.05], trafo3w_loading=[50.0])
    assert kb._active(res, {"12": [-10.0, 12.0]}, (0.92, 1.08)) == []
