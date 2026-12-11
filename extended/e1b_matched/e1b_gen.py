"""E1b generation: gold-status-matched control deletions (run B additions, label B2) and the fresh run C
(full, HARM deletion, matched control) for the 97 pairs."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import run_cached, sel_del
from harm97 import load, SNAP
from e4_second_reader import prompt

pools, qs, bge, cacheB, info = load()
H = {k: v for k, v in info.items() if v["R"]["HARM"]}
print("harm pairs", len(H), "eligible for matched control", sum(v["ctrl"] is not None for v in H.values()))
jobs = []
for (reader, q), v in sorted(H.items()):
    if v["ctrl"] is None: continue
    sel = tuple(sel_del(v["m"], v["ctrl"]))
    if (reader, "B", q, sel) not in cacheB: jobs.append([reader, "B2", q, list(sel)])
print("new run-B control answers needed", len(jobs))
for (reader, q), v in sorted(H.items()):
    m = v["m"]; jobs.append([reader, "C", q, list(range(m))]); jobs.append([reader, "C", q, sel_del(m, v["R"]["HARM"][0])])
    if v["ctrl"] is not None: jobs.append([reader, "C", q, sel_del(m, v["ctrl"])])
mk = lambda k: prompt(pools[k[2]]["question"], pools[k[2]]["fragments"], list(k[3]))
run_cached("E1b", jobs, HERE / "e1b_answers.jsonl", mk, lambda k: SNAP[k[0]], workers=8)
print("done")
