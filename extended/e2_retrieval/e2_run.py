"""E2 reader runs on the retrieved pools.
  --stage A    full context + 10 single deletions, three API readers
  --stage sel  budgeted selection arms (needs A)
  --stage B    independent run B for the harmful-passage audit (needs A; must start >= 1 h after A ended)
  --estimate   token/cost estimate only"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import jl, run_cached, load_cache, sel_del, PRICE
from cfa_lib import metrics, normalize, exact_cfa_score, rank, budget_select
from e6_lib import contains
from e4_second_reader import prompt, render, enc

READERS = ["gpt-4o-mini-2024-07-18", "gpt-4.1-mini-2025-04-14", "gemini-3.5-flash-lite"]
BUDGETS = [256, 512, 768]; K = 3
CACHE = lambda m: HERE / f"answers_{m}.jsonl"


def pools(): return {r["question_group"]: r for r in jl(HERE / "data/pools_ret.jsonl")}


def view(C, model, q, p, run="A"):
    m = len(p["fragments"]); full = C[[model, run, q, list(range(m))]]; dels = [C[[model, run, q, sel_del(m, i)]] for i in range(m)]
    cf = metrics(full, p["golds"])["cover"]; dc = np.array([metrics(d, p["golds"])["cover"] for d in dels])
    return {"ans": full, "dels": dels, "cf": cf, "dc": dc, "change": np.array([normalize(d) != normalize(full) for d in dels], float)}


def rules(model, q, v, p):
    fr = p["fragments"]; m = len(fr); b = np.array([f["bge"] for f in fr]); harm = v["dc"] > v["cf"]; wrong = v["cf"] == 0
    ev = np.array([f["is_gold"] for f in fr], bool); out = {"HARM": [], "CONT": [], "RANDM": []}
    rng = np.random.default_rng(int(hashlib.sha256(f"e2|{model}|{q}".encode()).hexdigest()[:16], 16))
    if harm.any():
        c = np.where(harm)[0]; h = int(c[np.argmin(b[c])]); out["HARM"] = [h]
        cand = sorted(int(i) for i in range(m) if ev[i] == ev[h] and not harm[i]) or sorted(int(i) for i in range(m) if not harm[i])
        out["RANDM"] = [int(x) for x in rng.permutation(cand)[:K]]
    cont = contains(v["ans"], fr) * wrong
    if cont.max() > 0.5:
        c = np.where(cont > 0.5)[0]; out["CONT"] = [int(c[np.argmin(b[c])])]
    return out


def selections(P, V, model, q):
    p = P[q]; fr = p["fragments"]; m = len(fr); b = np.array([f["bge"] for f in fr]); v = V[model][q]
    others = [r for r in READERS if r != model]
    rk = {"bge": rank(b, b), "anscont": rank(contains(v["ans"], fr), b), "cfa_exact": rank(exact_cfa_score(v["ans"], v["dels"]), b),
          "cfa_transfer": rank(np.mean([V[o][q]["change"] for o in others], axis=0), b)}
    memo = {}
    def ntok(idxs):
        k = tuple(idxs)
        if k not in memo: memo[k] = len(enc.encode(render(fr, list(idxs))))
        return memo[k]
    sels = {f"{n}_tok{B}": budget_select(r, ntok, B) for n, r in rk.items() for B in BUDGETS}
    return sels, {k: ntok(s) for k, s in sels.items()}, ntok(list(range(m)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--estimate", action="store_true"); ap.add_argument("--readers", default=",".join(READERS))
    a = ap.parse_args(); P = pools(); qs = sorted(P); readers = a.readers.split(",")
    mk = lambda k: prompt(P[k[2]]["question"], P[k[2]]["fragments"], list(k[3]))
    for model in readers:
        m10 = lambda q: len(P[q]["fragments"])
        if a.stage == "A":
            jobs = [[model, "A", q, list(range(m10(q)))] for q in qs] + [[model, "A", q, sel_del(m10(q), i)] for q in qs for i in reversed(range(m10(q)))]
        else:
            V = {r: {q: view(load_cache(CACHE(r)), r, q, P[q]) for q in qs} for r in READERS}
            if a.stage == "sel":
                jobs = [[model, "S", q, s] for q in qs for s in selections(P, V, model, q)[0].values()]
            elif a.stage == "B":
                endA = max(r["t"] for r in jl(CACHE(model)) if r["k"][1] == "A"); gap = time.time() - endA
                print(model, f"run A ended {gap/60:.0f} min ago"); assert gap >= 3600 or a.estimate, "design: run B starts at least 1 h after run A ended"
                jobs = [[model, "B", q, list(range(m10(q)))] for q in qs]
                for q in qs:
                    R = rules(model, q, V[model][q], P[q]); jobs += [[model, "B", q, sel_del(m10(q), i)] for k in R for i in R[k]]
        if a.estimate:
            C = load_cache(CACHE(model)); todo = [k for k in jobs if k not in C]; tok = sum(len(enc.encode(mk(k))) + 8 for k in todo)
            print(f"{model} stage {a.stage}: todo {len(todo)} input {tok/1e6:.2f}M tok est ${(tok*PRICE[model][0] + len(todo)*12*PRICE[model][2])/1e6:.2f}"); continue
        run_cached("E2", jobs, CACHE(model), mk, lambda k: k[0], workers=12 if model.startswith("gpt") else 8, every=1000)
    print("stage done", a.stage)


if __name__ == "__main__":
    main()
