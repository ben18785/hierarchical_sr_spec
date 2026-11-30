"""Apply a change of canonicaliser to the committed corpora as a key map (rules canon_map_*).

    python canon_map.py keys  SRC_DIR keys.json
    python canon_map.py shard keys.json I N out.json CPU WALL_FACTOR
    python canon_map.py apply SRC_DIR OUT_DIR map.json SHARD...

The corpora store model -> keys, and every corpus key is the final form
(hsr.canonical.reduce_key) of what its builder derived from a law. A new
canonicaliser is applied without a rebuild by mapping every distinct key K to
reduce_key(K) (``shard``: CPU-time limit per key and a child-process backstop,
as workflow/scripts/canon_changes.py), then rewriting the files (``apply``,
cheap): per_model lists, freq (summed over merged keys, or recounted per model
where it is a per-model count), the key fields of curated / verification
entries, and the key counts in stats. The BioModels curated corpus (corpus.json)
keeps literals; its generalised map (corpus_generalised.json) is rebuilt as
rule corpus_generalised does, generalise(new literal key), in the shards.

A key whose reduction does not finish within the limit keeps its old key (a
rebuild has no limit there); a literal key whose generalisation does not
finish keeps the old generalised form, mapped. Both are listed in the map.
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

GEN = "corpus_generalised.json"
KEY_COUNT_STATS = ("distinct_keys", "distinct_keys_expressible", "model_key_pairs", "model_key_pairs_expressible")


def _files(src):
    return sorted(f for f in os.listdir(src) if f.startswith("corpus") and f.endswith(".json"))


def _keys_of(d):
    """Every key string held by a corpus file."""
    ks = {k for v in d.get("per_model", {}).values() for k in v}
    ks |= set(d.get("freq", {}))
    for v in d.get("curated", {}).values():
        ks |= set(v)
    for v in d.get("verification", {}).values():
        if isinstance(v, dict) and v.get("key"):
            ks.add(v["key"])
    return ks


def _generalise(key):
    from hsr.grammar_compare import generalise
    return generalise(key)


cc.STEPS["generalise"] = _generalise


# ------------------------------------------------------------------- steps
def keys(src, out):
    plain, literal = set(), set()
    for f in _files(src):
        if f == GEN:
            continue
        with open(os.path.join(src, f)) as fh:
            ks = _keys_of(json.load(fh))
        (literal if f == "corpus.json" else plain).update(ks)
    with open(os.path.join(src, GEN)) as fh:
        gen = json.load(fh)["map"]
    literal |= set(gen)
    allk = sorted(plain | literal, key=lambda k: (len(k), k))
    with open(out, "w") as fh:
        json.dump({"keys": [{"key": k, "literal": k in literal} for k in allk]}, fh, indent=0)
    print(len(allk), "keys;", len(literal), "BioModels curated (literal) keys", flush=True)


def shard(keys_path, i, n, out, cpu, wall_factor):
    i, n, cpu = int(i), int(n), float(cpu)
    with open(keys_path) as fh:
        mine = json.load(fh)["keys"][i::n]
    W = cc.Worker(wall_factor)
    res = {}
    t0 = time.time()
    try:
        for j, e in enumerate(mine):
            t1 = time.time()
            st, v = W("reduce", (e["key"],), cpu)
            r = {"status": st, "new": v if st == "ok" and v else e["key"]}
            if e["literal"]:
                st2, g = W("generalise", (r["new"],), cpu)
                r["gen_status"] = st2
                r["gen"] = g if st2 == "ok" else None
            r["seconds"] = round(time.time() - t1, 2)
            res[e["key"]] = r
            bad = st != "ok" or r.get("gen_status", "ok") != "ok"
            if bad or j % 50 == 0:
                print(f"{j}/{len(mine)} {time.time() - t0:.0f}s {r['seconds']}s {st} {r.get('gen_status', '')} "
                      f"{e['key'][:120]}", flush=True)
    finally:
        W.close()
    with open(out, "w") as fh:
        json.dump({"shard": f"{i}of{n}", "cpu_limit": cpu, "wall_factor": float(wall_factor), "results": res},
                  fh, indent=0)


def _map_list(ks, M):
    return sorted({M.get(k, k) for k in ks})


def _rewrite(d, M):
    """Corpus file d with every key mapped through M (in place); returns the number of keys changed."""
    pm = d.get("per_model")
    old_freq = d.get("freq")
    per_model_freq = old_freq is not None and pm is not None and \
        old_freq == dict(Counter(k for v in pm.values() for k in set(v)))
    old_stats = dict(d.get("stats", {}))
    checks = {}
    if pm is not None:
        distinct = {k for v in pm.values() for k in v}
        pairs = sum(len(set(v)) for v in pm.values())
        ne = len(d.get("not_expressible", {}))
        checks = {"distinct_keys": len(distinct), "distinct_keys_expressible": len(distinct) - ne,
                  "model_key_pairs": pairs, "model_key_pairs_expressible": pairs}
        d["per_model"] = {m: _map_list(v, M) for m, v in pm.items()}
    if old_freq is not None:
        # same order as before (first appearance of each new key)
        f = {}
        for k, n in old_freq.items():
            f[M.get(k, k)] = f.get(M.get(k, k), 0) + n
        if per_model_freq:
            c = Counter(k for v in d["per_model"].values() for k in v)
            f = {k: c[k] for k in f}
        d["freq"] = f
    if "curated" in d:
        d["curated"] = {name: _map_list(v, M) for name, v in d["curated"].items()}
    for v in d.get("verification", {}).values():
        if isinstance(v, dict) and v.get("key"):
            v["key"] = M.get(v["key"], v["key"])
    if pm is not None and "stats" in d:
        distinct = {k for v in d["per_model"].values() for k in v}
        pairs = sum(len(v) for v in d["per_model"].values())
        ne = len(d.get("not_expressible", {}))
        new = {"distinct_keys": len(distinct), "distinct_keys_expressible": len(distinct) - ne,
               "model_key_pairs": pairs, "model_key_pairs_expressible": pairs}
        for s in KEY_COUNT_STATS:
            # only stats that were these counts (model_key_pairs_expressible equals the pairs when every key
            # is expressible, as in every committed corpus)
            if s in old_stats and old_stats[s] == checks[s]:
                d["stats"][s] = new[s]
    return d


def _format(text, d):
    """(indent, sort_keys, trailing newline) of a JSON file as written by its builder."""
    lines = text.split("\n", 2)
    indent = len(lines[1]) - len(lines[1].lstrip(" ")) if len(lines) > 1 else 0
    return indent, list(d) == sorted(d), text.endswith("\n")


def _write(path, d, fmt):
    indent, sort_keys, nl = fmt
    with open(path, "w") as fh:
        json.dump(d, fh, indent=indent, sort_keys=sort_keys)
        if nl:
            fh.write("\n")


def apply(src, out_dir, map_out, *shards):
    R, meta = {}, {}
    for p in shards:
        with open(p) as fh:
            dd = json.load(fh)
        meta = {k: dd[k] for k in ("cpu_limit", "wall_factor")}
        R.update(dd["results"])
    M = {k: r["new"] for k, r in R.items()}
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for f in _files(src):
        if f == GEN:
            continue
        with open(os.path.join(src, f)) as fh:
            text = fh.read()
        d = json.loads(text)
        fmt = _format(text, d)
        before = _keys_of(d)
        missing = sorted(before - set(M))
        if missing:
            raise SystemExit(f"{f}: {len(missing)} keys not in the map (first: {missing[0]})")
        _rewrite(d, M)
        after = _keys_of(d)
        summary[f] = {"keys_before": len(before), "keys_after": len(after),
                      "keys_changed": sum(1 for k in before if M[k] != k)}
        _write(os.path.join(out_dir, f), d, fmt)
    # generalised map of the new BioModels literal keys (as rule corpus_generalised: generalise(key))
    with open(os.path.join(src, GEN)) as fh:
        text = fh.read()
    g = json.loads(text)
    gfmt = _format(text, g)
    with open(os.path.join(out_dir, "corpus.json")) as fh:
        lits = sorted({k for v in json.load(fh)["per_model"].values() for k in v})
    by_new = {}
    for k, r in R.items():
        if "gen" in r:
            by_new.setdefault(r["new"], r)
    # a literal key whose generalisation did not finish keeps the old generalised form of its old
    # literal key(s), mapped (listed as generalised_fallback)
    old_gen = g["map"]
    gm, gen_missing, fallback = {}, [], {}
    for k in lits:
        r = by_new.get(k)
        if r is not None and r.get("gen_status") == "ok":
            gm[k] = r["gen"]
            continue
        olds = sorted({old_gen[o] for o, rr in R.items() if rr["new"] == k and old_gen.get(o)})
        if len(olds) == 1:
            gm[k] = M.get(olds[0], olds[0])
            fallback[k] = gm[k]
        else:
            gen_missing.append(k)
            gm[k] = None
    g["map"] = gm
    _write(os.path.join(out_dir, GEN), g, gfmt)
    status = Counter(r["status"] for r in R.values())
    gstatus = Counter(r["gen_status"] for r in R.values() if "gen_status" in r)
    with open(map_out, "w") as fh:
        json.dump({"limits": meta, "status": dict(status), "gen_status": dict(gstatus), "files": summary,
                   "generalised_missing": gen_missing, "generalised_fallback": fallback,
                   "not_reduced": sorted(k for k, r in R.items() if r["status"] != "ok"),
                   "map": {k: M[k] for k in sorted(M)}}, fh, indent=0, sort_keys=True)
    print(json.dumps({"status": status, "gen_status": gstatus, "files": summary}, indent=1, default=dict))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"keys": keys, "shard": shard, "apply": apply}[cmd](*args)
