"""E4 audit of the compressors with CFA roles (no reader calls).  Roles: fresh LOO runs (GPT-4.1-mini, Gemini-3.5-flash-lite,
Qwen3-4B HF) and the stored signed grid (six readers).  Question-clustered bootstrap for the kept shares."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import jl, REPRO
from cfa_lib import load_pools, load_signed, boot_indices, normalize
from e6_lib import READERS6, NICE
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
P = load_pools(); qs = sorted(P); bge = json.load(open(REPRO / "outputs/e3_bge_reranker_scores.json"))["scores"]
ds = np.array([P[q]["dataset"] for q in qs]); bi = boot_indices(ds, 2000, 0)
prov = {r["q"]: r for r in jl(HERE / "provence.jsonl")}; ll = {r["q"]: r for r in jl(HERE / "llmlingua2.jsonl")} if (HERE / "llmlingua2.jsonl").exists() else {}
ROLES = {}
for name, path in (("GPT-4.1-mini (fresh LOO)", "inputs_e6/e7_loo_gpt.jsonl"), ("Gemini-3.5-flash-lite (fresh LOO)", "inputs_e6/e7_loo_gemini.jsonl"), ("Qwen3-4B HF (fresh LOO)", "inputs_e1/e1_loo.jsonl")):
    ROLES[name] = {}
    for r in jl(REPRO / path):
        cf = r["full_metrics"]["cover"]; ROLES[name][r["question_group"]] = ["supporting" if d["cover"] < cf else "harmful" if d["cover"] > cf else "brittle" if c else "inert" for d, c in zip(r["delete_metrics"], r["delete_changes"])]
for rd in READERS6:
    S = load_signed(rd); ROLES[NICE[rd] + " (signed grid)"] = {q: [f["del_role"] for f in S[q]["fragments"]] for q in qs}
ntok = lambda s: len(enc.encode(s))
def share(num, den):
    num = np.asarray(num, float); den = np.asarray(den, float)
    if den.sum() == 0: return None
    b = num[bi].sum(1) / np.maximum(den[bi].sum(1), 1e-9)
    return {"share": float(num.sum() / den.sum()), "ci95": [float(x) for x in np.nanpercentile(b, [2.5, 97.5])], "n": int(den.sum())}
OUT = {}
for thr in ("0.1", "0.5"):
    keptP = {}; fracP = {}; keptB = {}; fracL = {}; keptL = {}
    for q in qs:
        fr = P[q]["fragments"]; m = len(fr); it = {i: x for i, t, x in prov[q][f"thr{thr}"]["items"]}
        keptP[q] = np.array([i in it for i in range(m)], float); fracP[q] = np.array([ntok(it[i]) / max(1, ntok(fr[i]["text"])) if i in it else 0.0 for i in range(m)])
        k = int(keptP[q].sum()); top = np.argsort(-np.array(bge[q]), kind="stable")[:k]; keptB[q] = np.array([i in set(top.tolist()) for i in range(m)], float)
        if q in ll:
            il = {i: x for i, t, x in ll[q][f"thr{thr}"]["items"]}; fracL[q] = np.array([ntok(il[i]) / max(1, ntok(fr[i]["text"])) if i in il else 0.0 for i in range(m)])
    gold = {q: np.array([f["is_gold"] for f in P[q]["fragments"]], bool) for q in qs}
    o = {"passages_kept_mean": float(np.mean([keptP[q].sum() for q in qs])), "gold_kept_provence": share([keptP[q][gold[q]].sum() for q in qs], [gold[q].sum() for q in qs]),
         "gold_kept_bge_topk": share([keptB[q][gold[q]].sum() for q in qs], [gold[q].sum() for q in qs]), "readers": {}}
    for name, R in ROLES.items():
        e = {}
        for role in ("supporting", "harmful", "brittle", "inert"):
            msk = {q: np.array([x == role for x in R[q]]) for q in qs}; den = [msk[q].sum() for q in qs]
            e[role] = {"provence_kept": share([keptP[q][msk[q]].sum() for q in qs], den), "provence_token_share": share([fracP[q][msk[q]].sum() for q in qs], den), "bge_topk_kept": share([keptB[q][msk[q]].sum() for q in qs], den)}
            if len(fracL) == len(qs): e[role]["llmlingua2_token_share"] = share([fracL[q][msk[q]].sum() for q in qs], den)
        # difference Provence - bge-topk on supporting kept, harmful removed
        for role in ("supporting", "harmful"):
            msk = {q: np.array([x == role for x in R[q]]) for q in qs}; d = np.array([(keptP[q][msk[q]] - keptB[q][msk[q]]).sum() for q in qs]); den = np.array([msk[q].sum() for q in qs], float)
            b = d[bi].sum(1) / np.maximum(den[bi].sum(1), 1e-9); e[f"{role}_kept_provence_minus_bge"] = {"diff": float(d.sum() / max(den.sum(), 1)), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])]}
        o["readers"][name] = e
    OUT[thr] = o
    print(f"\n=== Provence threshold {thr}: passages kept/q {o['passages_kept_mean']:.2f}; gold kept Provence {o['gold_kept_provence']['share']:.3f} vs bge top-k {o['gold_kept_bge_topk']['share']:.3f}")
    for name, e in o["readers"].items():
        g = lambda role, k: (f"{e[role][k]['share']:.2f}" if e[role].get(k) else "-")
        print(f"  {name:36s} kept by Provence: sup {g('supporting','provence_kept')} (n={e['supporting']['provence_kept']['n']}) harm {g('harmful','provence_kept')} (n={e['harmful']['provence_kept']['n']}) brittle {g('brittle','provence_kept')} inert {g('inert','provence_kept')}"
              f" | bge top-k: sup {g('supporting','bge_topk_kept')} harm {g('harmful','bge_topk_kept')} | LL2 token share: sup {g('supporting','llmlingua2_token_share')} harm {g('harmful','llmlingua2_token_share')} inert {g('inert','llmlingua2_token_share')}"
              f" | sup P-bge {e['supporting_kept_provence_minus_bge']['diff']:+.3f} [{e['supporting_kept_provence_minus_bge']['ci95'][0]:+.3f},{e['supporting_kept_provence_minus_bge']['ci95'][1]:+.3f}] harm P-bge {e['harmful_kept_provence_minus_bge']['diff']:+.3f} [{e['harmful_kept_provence_minus_bge']['ci95'][0]:+.3f},{e['harmful_kept_provence_minus_bge']['ci95'][1]:+.3f}]")
json.dump(OUT, open(HERE / "e4_audit.json", "w"), indent=1)
