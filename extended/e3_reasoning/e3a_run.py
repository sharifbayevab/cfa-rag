"""E3a: reasoning reader through the API (gpt-5-mini, default reasoning effort) on S150 with the datasets' pools.
  --stage pilot   3 calls, technical format check only
  --stage A       full context + LOO
  --stage B       new full-context answers for S150 + deletions required by HARM / CONT / RAND-M (rules from run A)"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import run_cached, load_cache, sel_del, s150, REPRO
from cfa_lib import load_pools, metrics
from harm97 import rules
from e4_second_reader import prompt
import os
MODEL = os.environ.get("E3_MODEL", "gpt-5-mini-2025-08-07"); NAME = {"gpt-5-mini-2025-08-07": "openai-gpt-5-mini", "gemini-2.5-flash": "gemini-gemini-2.5-flash"}[MODEL]
CACHE = HERE / ("e3a_answers.jsonl" if MODEL.startswith("gpt") else "e3a2_answers.jsonl"); EXP = "E3a" if MODEL.startswith("gpt") else "E3a2"; MAXTOK = 48 if MODEL.startswith("gpt") else 4000

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); a = ap.parse_args()
    P = load_pools(); qs = s150(P); mk = lambda k: prompt(P[k[2]]["question"], P[k[2]]["fragments"], list(k[3])); M = lambda q: len(P[q]["fragments"])
    if a.stage == "pilot":
        C = run_cached(EXP, [[MODEL, "pilot", q, list(range(M(q)))] for q in sorted(P)[-3:]], HERE / f"{EXP.lower()}_pilot.jsonl", mk, lambda k: MODEL, max_tokens=MAXTOK, workers=3)
        for q in sorted(P)[-3:]: print(repr(C[[MODEL, "pilot", q, list(range(M(q)))]]), C.meta([MODEL, "pilot", q, list(range(M(q)))]))
        return
    if a.stage == "A":
        jobs = [[MODEL, "A", q, list(range(M(q)))] for q in qs] + [[MODEL, "A", q, sel_del(M(q), i)] for q in qs for i in reversed(range(M(q)))]
    if a.stage == "B":
        C = load_cache(CACHE); bge = json.load(open(REPRO / "outputs/e3_bge_reranker_scores.json"))["scores"]; jobs = [[MODEL, "B", q, list(range(M(q)))] for q in qs]
        for q in qs:
            p = P[q]; m = M(q); full = C[[MODEL, "A", q, list(range(m))]]
            v = {"cf": metrics(full, p["golds"])["cover"], "dc": np.array([metrics(C[[MODEL, "A", q, sel_del(m, i)]], p["golds"])["cover"] for i in range(m)]), "ans": full}
            R = rules(NAME, q, v, p, np.array(bge[q], float)); jobs += [[MODEL, "B", q, sel_del(m, i)] for k in ("HARM", "CONT", "RANDM") for i in R[k]]
    run_cached(EXP, jobs, CACHE, mk, lambda k: MODEL, max_tokens=MAXTOK, workers=16, every=300); print("stage done", a.stage)

if __name__ == "__main__":
    main()
