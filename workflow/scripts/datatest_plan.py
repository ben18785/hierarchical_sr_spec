"""Matrices of .github/workflows/datatest.yml from config/datatest.yaml (pilot overrides with --pilot).

    python datatest_plan.py [--pilot]   -> lines key=json for $GITHUB_OUTPUT
"""
import json
import sys

import yaml

c = yaml.safe_load(open("config/datatest.yaml"))["datatest"]
if "--pilot" in sys.argv:
    for k, v in c["pilot"].items():
        c[k] = {**c[k], **v} if isinstance(v, dict) and isinstance(c.get(k), dict) else v
sets = {"L0": "L0"}
for F in c["families"].values():
    sets["L1-" + "+".join(sorted(F["provenance"]))] = "L1"
    sets[f"L2-{F['subfield']}"] = "L2"
np_, ne = c["pysr"]["shards"], c["evidence_shards"]
pj = min(np_, max(1, np_ // 4))
ej = min(ne, max(1, ne // 4))
print("sets=" + json.dumps(sorted(sets)))
pairs = sorted({("L1-" + "+".join(sorted(F["provenance"])), F["subfield"]) for F in c["families"].values()})
print("subpairs=" + json.dumps([{"set": a, "f": b, "i": i} for i, (a, b) in enumerate(pairs)]))
print("subpriors=" + json.dumps(c["variants"]["subfield_priors"]))
print("priors=" + json.dumps(c["priors"]))
print(f"pysr_shards={np_}")
print("pysr_jobs=" + json.dumps(list(range(pj))))
print(f"pysr_njobs={pj}")
print(f"ev_shards={ne}")
print("ev_jobs=" + json.dumps(list(range(ej))))
print(f"ev_njobs={ej}")
