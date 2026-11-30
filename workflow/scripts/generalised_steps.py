"""The generalised map (results/grammar/generalised.json), sharded (rules generalised_*).

    python generalised_steps.py keys  keys.json
    python generalised_steps.py shard keys.json I N out.json CPU WALL_FACTOR
    python generalised_steps.py merge out.json status.json SHARD...

hsr.grammar_compare.generalised_map maps every corpus.json and candidate key K
to reduce_key(generalise(K)) (None if it cannot be parsed or coded). With the
canon canonicaliser reduce_key is slow on some keys (seconds to minutes, a few
never finish), so the map is computed in shards on GitHub Actions, each step
under a CPU-time limit with a child-process backstop (as
workflow/scripts/canon_map.py). A key whose reduction does not finish keeps
generalise(K) (as the key map keeps the old key); a key whose generalisation
does not finish maps to None (dropped, as an unparseable key). Both are listed
in the status file. Otherwise the output is exactly generalised_map().
"""
import json
import os
import sys
import time
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import canon_changes as cc  # noqa: E402


def _generalise(key):
    from hsr.grammar_compare import generalise
    return generalise(key)


def _reduce_checked(key):
    """reduce_key(key), checked to be codable as generalised_map does (raises otherwise)."""
    from hsr.canonical import reduce_key
    from hsr.candidates import skeleton_from_key
    from hsr.grammar_compare import context_counts
    kk = reduce_key(key)
    context_counts(skeleton_from_key(kk).expr)
    return kk


def _check(key):
    from hsr.candidates import skeleton_from_key
    from hsr.grammar_compare import context_counts
    context_counts(skeleton_from_key(key).expr)
    return key


cc.STEPS.update({"gen": _generalise, "genreduce": _reduce_checked, "gencheck": _check})


def keys(out):
    from hsr.grammar_compare import CANDIDATES, CORPUS
    with open(CORPUS) as fh:
        ks = {k for v in json.load(fh)["per_model"].values() for k in v}
    with open(CANDIDATES) as fh:
        ks |= set(json.load(fh)["keys"])
    allk = sorted(ks, key=lambda k: (len(k), k))
    with open(out, "w") as fh:
        json.dump({"keys": allk}, fh, indent=0)
    print(len(allk), "keys", flush=True)


def shard(keys_path, i, n, out, cpu, wall_factor):
    i, n, cpu = int(i), int(n), float(cpu)
    with open(keys_path) as fh:
        mine = json.load(fh)["keys"][i::n]
    W = cc.Worker(wall_factor)
    res = {}
    t0 = time.time()
    try:
        for j, key in enumerate(mine):
            t1 = time.time()
            st, g = W("gen", (key,), cpu)
            r = {"gen_status": st}
            if st != "ok":
                r["value"] = None
            else:
                st2, kk = W("genreduce", (g,), cpu)
                r["reduce_status"] = st2
                if st2 == "ok":
                    r["value"] = kk
                elif st2 == "error":
                    r["value"] = None          # as generalised_map: any exception -> None
                else:                           # timeout / hang: keep generalise(key) if codable
                    st3, _ = W("gencheck", (g,), cpu)
                    r["value"] = g if st3 == "ok" else None
            r["seconds"] = round(time.time() - t1, 2)
            res[key] = r
            if r.get("reduce_status", st) != "ok" or j % 100 == 0:
                print(f"{j}/{len(mine)} {time.time() - t0:.0f}s {r['seconds']}s {st} {r.get('reduce_status', '')} "
                      f"{key[:120]}", flush=True)
    finally:
        W.close()
    with open(out, "w") as fh:
        json.dump({"shard": f"{i}of{n}", "cpu_limit": cpu, "wall_factor": float(wall_factor), "results": res},
                  fh, indent=0)


def merge(out, status_out, *shards):
    res = {}
    for p in shards:
        with open(p) as fh:
            res.update(json.load(fh)["results"])
    gmap = {k: res[k]["value"] for k in sorted(res)}
    with open(out, "w") as fh:
        json.dump(gmap, fh)
    st = Counter(f"{r['gen_status']}/{r.get('reduce_status', '-')}" for r in res.values())
    slow = sorted(((r["seconds"], k) for k, r in res.items()), reverse=True)[:20]
    not_reduced = sorted(k for k, r in res.items() if r.get("reduce_status") not in (None, "ok", "error"))
    with open(status_out, "w") as fh:
        json.dump({"keys": len(res), "status": dict(st), "none": sum(v is None for v in gmap.values()),
                   "not_reduced": not_reduced, "slowest": slow,
                   "total_seconds": round(sum(r["seconds"] for r in res.values()), 1)}, fh, indent=1)
    print(json.dumps(dict(st)), len(not_reduced), "not reduced", flush=True)


if __name__ == "__main__":
    {"keys": keys, "shard": shard, "merge": merge}[sys.argv[1]](*sys.argv[2:])
