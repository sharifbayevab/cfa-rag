"""S1: GPT-4.1 fresh full LOO (run C) on the 41 questions of its harmful pairs; recurrence of run-A labels over all passages."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import run_cached, sel_del
from harm97 import load
from cfa_lib import load_signed, metrics, normalize
from alib import role_names
from e4_second_reader import prompt
pools, qs, bge, cacheB, info = load(); R = "openai-gpt-4.1"; M = "gpt-4.1-2025-04-14"
hq = sorted(q for (r, q), v in info.items() if r == R and v["R"]["HARM"]); print("questions", len(hq))
jobs = [[M, "C", q, list(range(len(pools[q]["fragments"])))] for q in hq] + [[M, "C", q, sel_del(len(pools[q]["fragments"]), i)] for q in hq for i in reversed(range(len(pools[q]["fragments"])))]
C = run_cached("S1", jobs, HERE / "s1_answers.jsonl", lambda k: prompt(pools[k[2]]["question"], pools[k[2]]["fragments"], list(k[3])), lambda k: M, workers=10)
S = load_signed(R); n = {}; tab = {}
def add(k, a=1): n[k] = n.get(k, 0) + a
for q in hq:
    p = pools[q]; m = len(p["fragments"]); s = S[q]; full = C[[M, "C", q, list(range(m))]]; dels = [C[[M, "C", q, sel_del(m, i)]] for i in range(m)]
    cf = metrics(full, p["golds"])["cover"]; dc = np.array([metrics(d, p["golds"])["cover"] for d in dels]); ch = np.array([normalize(d) != normalize(full) for d in dels])
    rc = role_names(cf, dc, ch); ra = np.array([f["del_role"] for f in s["fragments"]])
    add("questions"); add("full_same_A_C", normalize(full) == normalize(s["full"]["answer"])); add("full_cover_same", cf == s["full"]["cover"]); add("C_full_wrong", cf == 0)
    for a, c in zip(ra, rc): tab[(a, c)] = tab.get((a, c), 0) + 1
    i = info[(R, q)]["R"]["HARM"][0]; add("selected_harm_recurs", rc[i] == "harmful")
    add("harm_A", int((ra == "harmful").sum())); add("harm_A_recur", int(((ra == "harmful") & (rc == "harmful")).sum()))
    if cf == 0: add("harm_A_given_C_wrong", int((ra == "harmful").sum())); add("harm_A_recur_given_C_wrong", int(((ra == "harmful") & (rc == "harmful")).sum()))
    chA = np.array([f["del_flip"] > 0 for f in s["fragments"]]); add("change_A", int(chA.sum())); add("change_A_recur", int((chA & ch).sum())); add("passages", m); add("change_C", int(ch.sum())); add("label_agree_change", int((chA == ch).sum()))
out = {"counts": {k: int(v) for k, v in n.items()}, "role_A_to_role_C": {f"{a}->{c}": v for (a, c), v in sorted(tab.items())}}
json.dump(out, open(HERE / "s1_results.json", "w"), indent=1); print(json.dumps(out, indent=1))
