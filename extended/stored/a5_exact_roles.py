"""Analysis 5 (stored outputs): role mix of the passages that exact CFA promotes (z=1) and the donor-consensus score by role."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPRO = HERE.parents[2] / "experiments/repro"; sys.path.insert(0, str(REPRO))
from cfa_lib import jl, load_pools, GRID_GENS
from selector_oof import load_aligned
pools = load_pools(); qs = sorted(pools)
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from cfa_lib import load_features
    feats, labels, names = load_features()
out = {}
for name, path, tgt in (("GPT-4.1-mini", "inputs_e6/e7_loo_gpt.jsonl", "openai-gpt-4.1-mini"), ("Gemini-3.5-flash-lite", "inputs_e6/e7_loo_gemini.jsonl", None), ("Qwen3-4B (HF)", "inputs_e1/e1_loo.jsonl", None)):
    F = {r["question_group"]: r for r in jl(REPRO / path)}; donors = [g for g in GRID_GENS if g != tgt]
    n = dict(sup=0, harm=0, brit=0, inert=0); tr = dict(sup=[], harm=[], brit=[], inert=[]); nz = []; qzero = 0
    for q in qs:
        f = F[q]; cf = f["full_metrics"]["cover"]; dc = np.array([x["cover"] for x in f["delete_metrics"]]); z = np.array(f["delete_changes"]) > 0
        t = np.mean([labels[g][q] for g in donors], 0); nz.append(z.sum()); qzero += z.sum() == 0
        for i in range(len(z)):
            k = "inert" if not z[i] else "sup" if dc[i] < cf else "harm" if dc[i] > cf else "brit"
            n[k] += 1; tr[k].append(t[i])
    ch = n["sup"] + n["harm"] + n["brit"]
    out[name] = {"changed_passages": ch, "supporting_share": round(n["sup"] / ch, 3), "harmful_share": round(n["harm"] / ch, 3), "brittle_share": round(n["brit"] / ch, 3),
                 "mean_transferred_score_by_role": {k: round(float(np.mean(v)), 3) for k, v in tr.items()}, "mean_changed_per_question": round(float(np.mean(nz)), 2), "questions_with_no_changed_passage": int(qzero)}
    print(name, json.dumps(out[name]))
json.dump(out, open(HERE / "a5_exact_roles.json", "w"), indent=1)
