"""S2: LLM utility-judgement baseline (one call per question to the reader itself), within-gold AUC for the supporting role (fresh LOO of November)."""
import json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import run_cached, REPRO, jl
from cfa_lib import load_pools, boot_indices, load_signed, GRID_GENS, load_features
from e6_lib import contains
from e4_second_reader import render
from alib import auc, nm, nmd, f3, f
P = load_pools(); qs = sorted(P); bge = json.load(open(REPRO / "outputs/e3_bge_reranker_scores.json"))["scores"]
ds = np.array([P[q]["dataset"] for q in qs]); bi = boot_indices(ds, 2000, 0); feats, labels, names = load_features()
READERS = {"gpt": ("gpt-4.1-mini-2025-04-14", "openai-gpt-4.1-mini"), "gemini": ("gemini-3.5-flash-lite", "gemini-gemini-3.5-flash-lite")}
def text(q):
    p = P[q]; return ("Below are numbered context passages and a question. Select the passages that are needed to answer the question correctly. "
                      "Reply with JSON only: {\"useful\": [passage numbers]}\n\n" f"Context:\n{render(p['fragments'], list(range(len(p['fragments']))))}\n\nQuestion: {p['question']}")
res = {}
for rd, (model, name) in READERS.items():
    C = run_cached("S2", [[model, "U", q] for q in qs], HERE / f"s2_utility_{rd}.jsonl", lambda k: text(k[2]), lambda k: k[0], max_tokens=80, workers=10)
    loo = {r["question_group"]: r for r in jl(REPRO / f"inputs_e6/e7_loo_{rd}.jsonl")}; donors = [g for g in GRID_GENS if g != name]
    per = {k: [] for k in ("utility", "utility+bge", "transfer", "anscont", "bge")}; bad = 0; nsel = []
    for q in qs:
        p = P[q]; fr = p["fragments"]; m = len(fr); mt = re.search(r"\[([\d,\s]*)\]", C[[model, "U", q]])
        if mt is None: bad += 1; u = np.zeros(m)
        else: u = np.zeros(m); [u.__setitem__(int(x) - 1, 1.0) for x in re.findall(r"\d+", mt.group(1)) if 1 <= int(x) <= m]
        nsel.append(u.sum()); L = loo[q]; y = np.array([a["cover"] < L["full_metrics"]["cover"] for a in L["delete_metrics"]]); gold = np.array([x["is_gold"] for x in fr], bool); b = np.array(bge[q])
        sc = {"utility": u, "utility+bge": u * 100 + (b - b.min()) / (b.max() - b.min() + 1e-9), "transfer": np.mean([labels[g][q] for g in donors], axis=0), "anscont": contains(L["full_answer"], fr), "bge": b}
        for k in per: per[k].append(auc(y[gold], sc[k][gold]))
    r = {"unparsed": bad, "mean_selected": float(np.mean(nsel)), "within_gold_auc": {k: nm(v, bi) for k, v in per.items()},
         "transfer-utility": nmd(per["transfer"], per["utility"], bi), "anscont-utility": nmd(per["anscont"], per["utility"], bi)}
    res[model] = r; print(model, "unparsed", bad, "selected/q", round(r["mean_selected"], 2), {k: f3(v) for k, v in r["within_gold_auc"].items()}, "| transfer-utility", f(r["transfer-utility"], 3), "| anscont-utility", f(r["anscont-utility"], 3))
json.dump(res, open(HERE / "s2_results.json", "w"), indent=1)
