"""Sensitivity row: pooled harmful-passage audit with and without Gemini-3.1-flash-lite.

Read-only: uses the stored run-A / run-B answers (experiments/repro/outputs/c1_confirm_answers.jsonl)
and the decision rules of c1_confirm.py / c1_confirm41.py. No model calls, no credentials.
Output: tables/gemini31_sensitivity.json
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
REPRO = ROOT / "experiments/repro"
sys.path.insert(0, str(REPRO))
from cfa_lib import boot_indices, load_pools, metrics, normalize  # noqa: E402
import c1_confirm as c1  # noqa: E402
import c1_confirm41 as c41  # noqa: E402

pools = load_pools(); qs = sorted(pools)
bge = json.load(open(REPRO / "outputs/e3_bge_reranker_scores.json"))["scores"]
cache = c1.load_cache()
ds = np.array([pools[q]["dataset"] for q in qs]); bi = boot_indices(ds, B=c1.B, seed=0)
USED = ("HARM", "CONT", "RANDM")
rows = {}
# GPT-4o-mini and GPT-4.1, exactly as in c1_confirm41.analyze
for r in (c41.R4O, c41.R41):
    V = c41.view(r, pools, qs); P = c41.plan(r, pools, qs, bge, V)
    D, fire, ab, nfire, ndone = c41.deltas(r, pools, qs, P, V, cache)
    assert nfire == ndone
    rows[r] = D
# Gemini-3.1-flash-lite, as in c1_confirm.analyze (300-question subset, NaN elsewhere)
V = c1.a_views(pools, qs, cache); g = c1.NEW
D = {k: np.full(len(qs), np.nan) for k in USED}; same = []
for qi, q in enumerate(qs):
    if q not in V[g]: continue
    p = pools[q]; m = len(p["fragments"]); full = cache[(g, "B", q, tuple(range(m)))]
    cb = metrics(full, p["golds"])["cover"]; same.append(normalize(full) == normalize(V[g][q]["ans"]))
    rl = c1.rules(g, q, V[g][q], p, np.array(bge[q], float))
    for k in USED:
        D[k][qi] = np.mean([metrics(cache[(g, "B", q, c1.sel_del(m, i))], p["golds"])["cover"] - cb for i in rl[k]]) if rl[k] else 0.0
rows[g] = D
def block(readers):
    st = lambda f: c1.pooled(np.stack([f(rows[r]) for r in readers]) * 100, bi)
    return {"HARM": st(lambda d: d["HARM"]), "CONT": st(lambda d: d["CONT"]), "RANDM": st(lambda d: d["RANDM"]),
            "T1_HARM-CONT": st(lambda d: d["HARM"] - d["CONT"]), "T2_HARM-RANDM": st(lambda d: d["HARM"] - d["RANDM"])}
out = {"gemini31_questions": len(same), "gemini31_full_same_A_B": int(sum(same)),
       "gemini31_only": block([g]),
       "gpt4omini_gpt41 (reported)": block([c41.R4O, c41.R41]),
       "gpt4omini_gemini31 (panel without GPT-4.1)": block([c41.R4O, g]),
       "three_readers": block([c41.R4O, c41.R41, g])}
json.dump(out, open(Path(__file__).with_name("gemini31_sensitivity.json"), "w"), indent=1)
for k, v in out.items():
    if isinstance(v, dict):
        print(k, {a: f"{b['mean']:+.2f} [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}] n={b['n_pairs']}" for a, b in v.items()})
    else: print(k, v)
