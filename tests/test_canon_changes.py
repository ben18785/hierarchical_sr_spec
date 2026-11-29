"""workflow/scripts/canon_changes.py: per-key limits, the child-process backstop and the shard -> report path."""
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "workflow", "scripts"))
import canon_changes as cc  # noqa: E402


def _sleep(_):
    time.sleep(30)          # no CPU time: only the wall-clock backstop stops it


def _spin(_):
    while True:
        pass


@pytest.fixture
def steps(monkeypatch):
    monkeypatch.setitem(cc.STEPS, "sleep", _sleep)
    monkeypatch.setitem(cc.STEPS, "spin", _spin)


def test_worker_statuses(steps):
    W = cc.Worker(wall_factor=2)
    try:
        t0 = time.time()
        assert W("sleep", ("x",), 0.5) == ("hang", None)
        assert time.time() - t0 < 10
        assert W("spin", ("x",), 0.5) == ("timeout", None)
        st, v = W("reduce", ("c0*c1*x1",), 30)        # a fresh child after the kill
        assert st == "ok" and v == "c0*x1"
    finally:
        W.close()


def test_key_work_records_hang(steps, monkeypatch):
    monkeypatch.setitem(cc.STEPS, "reduce", _sleep)
    W = cc.Worker(wall_factor=2)
    try:
        r = cc.key_work(lambda s, a, c: W(s, a, 0.5 if s == "reduce" else 30), "c0*x1", True, False, 30, 30)
    finally:
        W.close()
    assert r["reduce_status"] == "hang" and r["final"] == "c0*x1"
    assert r["red_status"] == "ok"


def _corpus(d, name, per_model, gen=None):
    p = cc._path(str(d), name)
    with open(p, "w") as fh:
        json.dump({"per_model": per_model}, fh)


def test_keys_shard_report(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    for name in cc.TRAIN + cc.HOLDOUT:
        _corpus(old, name, {"m1": ["c0*c1*x1", "c0*x1 + c1"], "m2": ["c0*x1"]})
        _corpus(new, name, {"m1": ["c0*x1", "c0*x1 + c1"], "m2": ["c0*x1"]})
    for d in (old, new):
        with open(d / "corpus_generalised.json", "w") as fh:
            json.dump({"map": {"c0*c1*x1": "c0*c1*x1", "c0*x1 + c1": "c0*x1 + c1", "c0*x1": "c0*x1"}}, fh)
    args = [str(old), str(new), str(old / "corpus_generalised.json"), str(new / "corpus_generalised.json")]
    kp = str(tmp_path / "keys.json")
    cc.keys(*args, kp)
    shards = []
    for i in range(2):
        sp = str(tmp_path / f"{i}of2.json")
        cc.shard(kp, i, 2, sp, 30, 30, 4, 10)
        shards.append(sp)
    md, js = str(tmp_path / "r.md"), str(tmp_path / "r.json")
    cc.report(*args, kp, md, js, *shards)
    out = json.load(open(js))
    p = out["per_source"]["modeldb"]
    assert p["changed_by_reduce"] == 1 and p["merged_groups"] == 1 and p["models_changed"] == 1
    assert p["red_report_old"] == 1 and p["red_report_new"] == 0
    assert out["missing"] == [] and out["n_keys"] == 3
    assert out["checks"][0]["old"] == "c0*c1*x1" and out["checks"][0]["new_fits_old"] < 1e-4
    assert "## Time outs" in open(md).read()


# ------------------------------------------------------------ canon_map.py
import canon_map as cm  # noqa: E402


def test_rewrite_merges_keys():
    d = {"per_model": {"m1": ["a", "b"], "m2": ["b"], "m3": ["c"]},
         "freq": {"a": 1, "b": 2, "c": 1},
         "stats": {"distinct_keys": 3, "model_key_pairs": 4, "laws": 9},
         "verification": {"v": {"key": "a", "formula": "x"}}, "not_expressible": {}}
    cm._rewrite(d, {"a": "b", "b": "b", "c": "c2"})
    assert d["per_model"] == {"m1": ["b"], "m2": ["b"], "m3": ["c2"]}
    assert d["freq"] == {"b": 2, "c2": 1}            # a per-model count: recounted
    assert d["stats"] == {"distinct_keys": 2, "model_key_pairs": 3, "laws": 9}
    assert d["verification"]["v"]["key"] == "b"
    e = {"per_model": {"m1": ["a", "b"]}, "freq": {"a": 5, "b": 2}, "curated": {"r": ["a"]}}
    cm._rewrite(e, {"a": "b", "b": "b"})
    assert e["freq"] == {"b": 7} and e["curated"] == {"r": ["b"]}   # a law count: summed
