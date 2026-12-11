"""E4 reader runs: Provence, LLMLingua-2 and selection arms at the actual reader tokens of the Provence context.
  python3 e4_run.py [--estimate]     then   python3 e4_run.py --analyze"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import jl, run_cached, load_cache, PRICE, REPRO
from cfa_lib import metrics, budget_select, load_pools, boot_indices, holm
from e4_second_reader import QA, render, enc
import e6_api_sweep, e7_reprobe
from alib import md, mc, f
READERS = {"gpt": "gpt-4.1-mini-2025-04-14", "gemini": "gemini-3.5-flash-lite"}
THR = ["0.1", "0.5"]; ARMS = {"bge": "bge", "anscont": "anscont_bge", "cfa_transfer": "cfa_transfer_bge", "cfa_exact": "cfa_exact_bge"}
render_c = lambda items: "\n".join(f"[{n}] {t}: {x}" for n, (i, t, x) in enumerate(items, 1))
wrap = lambda q, ctx: f"{QA}Context:\n{ctx}\n\nQuestion: {q}\nAnswer:"


def build(rd):
    stem = e6_api_sweep.CFG[rd][2]; O = REPRO / "outputs"
    cache = e7_reprobe.load_cache(O / f"{stem}_cache.jsonl", O / f"e7_{stem}_cache.jsonl", O / f"e6_{stem}_cache.jsonl")
    pools, plan = e6_api_sweep.build(rd, cache)
    prov = {r["q"]: r for r in jl(HERE / "provence.jsonl")}; ll = {r["q"]: r for r in jl(HERE / "llmlingua2.jsonl")}
    texts = {}; info = {}
    for q in sorted(pools):
        p = pools[q]; fr = p["fragments"]; m = len(fr); memo = {}
        def ntok(idxs):
            k = tuple(idxs)
            if k not in memo: memo[k] = len(enc.encode(render(fr, list(idxs))))
            return memo[k]
        info[q] = {"full": {"tokens": ntok(list(range(m))), "n_passages": m}}; texts[(q, "full")] = wrap(p["question"], render(fr, list(range(m))))
        for t in THR:
            T = prov[q][f"thr{t}"]["tokens"]
            for name, src in (("provence", prov), ("llmlingua2", ll)):
                it = src[q][f"thr{t}"]["items"]; texts[(q, f"{name}@{t}")] = wrap(p["question"], render_c(it)); info[q][f"{name}@{t}"] = {"tokens": src[q][f"thr{t}"]["tokens"], "n_passages": len(it), "kept": [x[0] for x in it]}
            for a, rk in ARMS.items():
                sel = budget_select(plan[q]["rankings"][rk], ntok, T); texts[(q, f"{a}@{t}")] = wrap(p["question"], render(fr, sel)); info[q][f"{a}@{t}"] = {"tokens": ntok(sel), "n_passages": len(sel), "kept": sel}
    return pools, texts, info


def report(model, qs, pools, arms, ans, info):
    ds = np.array([pools[q]["dataset"] for q in qs]); bi = boot_indices(ds, 2000, 0)
    M = {arm: {k: np.array([metrics(ans(q, arm), pools[q]["golds"])[k] for q in qs]) for k in ("cover", "em", "f1")} for arm in arms}
    r = {"arms": {arm: {"cover": mc(M[arm]["cover"], bi), "em": mc(M[arm]["em"], bi), "f1": mc(M[arm]["f1"], bi), "tokens_mean": float(np.mean([info[q][arm]["tokens"] for q in qs])),
                        "passages_mean": float(np.mean([info[q][arm]["n_passages"] for q in qs]))} for arm in arms}, "contrasts": {}}
    for t in THR:
        cs = {f"provence-{x}": md(M[f"provence@{t}"]["cover"], M[f"{x}@{t}"]["cover"], bi) for x in ("cfa_transfer", "anscont", "bge", "cfa_exact", "llmlingua2")}
        cs.update({f"llmlingua2-{x}": md(M[f"llmlingua2@{t}"]["cover"], M[f"{x}@{t}"]["cover"], bi) for x in ("cfa_transfer", "anscont", "bge")})
        cs.update({f"{x}-full": md(M[f"{x}@{t}"]["cover"], M["full"]["cover"], bi) for x in ("provence", "llmlingua2", "cfa_transfer", "anscont", "bge", "cfa_exact")})
        cs.update({"cfa_transfer-bge": md(M[f"cfa_transfer@{t}"]["cover"], M[f"bge@{t}"]["cover"], bi), "cfa_transfer-anscont": md(M[f"cfa_transfer@{t}"]["cover"], M[f"anscont@{t}"]["cover"], bi)})
        cs["provence-cfa_transfer (EM)"] = md(M[f"provence@{t}"]["em"], M[f"cfa_transfer@{t}"]["em"], bi)
        if t == "0.1":
            fam = ("provence-cfa_transfer", "provence-anscont", "llmlingua2-cfa_transfer"); adj = holm({k: cs[k]["p"] for k in fam})
            for k in fam: cs[k]["p_holm"] = adj[k]
        r["contrasts"][t] = cs
    print("==", model)
    for arm in arms: print(f"  {arm:18s} cover {f(r['arms'][arm]['cover'])} EM {r['arms'][arm]['em']['est']:.1f} F1 {r['arms'][arm]['f1']['est']:.1f} tok {r['arms'][arm]['tokens_mean']:.0f} passages {r['arms'][arm]['passages_mean']:.1f}")
    for t in THR: print(f"  thr {t}:", {k: f(v) for k, v in r["contrasts"][t].items()})
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--estimate", action="store_true"); ap.add_argument("--analyze", action="store_true"); ap.add_argument("--readers", default="gpt,gemini"); a = ap.parse_args(); res = {}
    for rd, model in READERS.items():
        if rd not in a.readers.split(","): continue
        pools, texts, info = build(rd); qs = sorted(pools); arms = sorted({k[1] for k in texts}); jobs = [[model, "E4", q, arm] for q in qs for arm in arms]
        mk = lambda k: texts[(k[2], k[3])]
        if a.estimate:
            tok = sum(len(enc.encode(mk(k))) + 8 for k in jobs); print(f"{model}: jobs {len(jobs)} input {tok/1e6:.2f}M est ${(tok*PRICE[model][0]+len(jobs)*12*PRICE[model][2])/1e6:.2f}"); continue
        if not a.analyze:
            run_cached("E4", jobs, HERE / f"e4_answers_{rd}.jsonl", mk, lambda k: k[0], workers=10, every=1000); continue
        C = load_cache(HERE / f"e4_answers_{rd}.jsonl")
        res[model] = report(model, qs, pools, arms, lambda q, arm: C[[model, "E4", q, arm]], info)
    if a.analyze and "qwen" in a.readers.split(","):
        rows = jl(HERE / "e4_qwen_answers.jsonl"); pools = load_pools(); qs = sorted({r["q"] for r in rows}); A = {(r["q"], r["arm"]): r for r in rows}; arms = sorted({r["arm"] for r in rows})
        info = {q: {arm: {"tokens": A[(q, arm)]["tokens"], "n_passages": A[(q, arm)]["n_passages"]} for arm in arms} for q in qs}
        res["Qwen3-4B-Instruct-2507 (HF, Spark)"] = report("Qwen3-4B (HF)", qs, pools, arms, lambda q, arm: A[(q, arm)]["answer"], info)
    if a.analyze: json.dump(res, open(HERE / "e4_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
