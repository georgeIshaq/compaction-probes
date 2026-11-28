"""Blind dump of the final summaries per problem in shuffled order (Summary A..D); the key goes to a separate file.

    python3 audit.py            writes out/audit_blind.txt and out/audit_key.json
"""
import glob
import gzip
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(20261125)
blind, key = [], {}
for path in sorted(glob.glob(f"{HERE}/out/problem_*.json.gz")):
    st = json.load(gzip.open(path, "rt"))
    if not st.get("final"):
        continue
    picks = st["final"]["picks"]
    items = [(c, picks[c][0]) for c in ("baseline", "random", "boost", "suppress") if picks.get(c)]
    rng.shuffle(items)
    blind.append(f"================ {st['pid']} ================")
    for letter, (cond, sid) in zip("ABCD", items):
        key[f"{st['pid']}:{letter}"] = {"cond": cond, "sid": sid}
        blind.append(f"\n--- Summary {letter} ---\n{st['sums'][sid]['text']}")
open(f"{HERE}/out/audit_blind.txt", "w").write("\n".join(blind) + "\n")
json.dump(key, open(f"{HERE}/out/audit_key.json", "w"), indent=1)
print("wrote", len(key), "summaries")
