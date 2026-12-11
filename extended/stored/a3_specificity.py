"""Analysis 3 (stored outputs): is there a reader-specific component? Target = FRESH supporting role (run B) among gold passages.
Predictors from the earlier grid: own label, each single other reader, same-family vs other-family single donors, 5-donor consensus, own + consensus."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
HERE = Path(__file__).resolve().parent; REPRO = HERE.parents[2] / "experiments/repro"; sys.path.insert(0, str(REPRO))
from cfa_lib import boot_indices, jl, load_pools, load_signed
from e6_lib import READERS6, FAMILY, contains
pools = load_pools(); qs = sorted(pools); ds = np.array([pools[q]["dataset"] for q in qs]); bi = boot_indices(ds, 2000, 0)
def auc(y, s):
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def m(a):
    b = np.array([np.nanmean(a[i]) for i in bi]); p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    return f"{np.nanmean(a):+.3f} [{np.percentile(b,2.5):+.3f}, {np.percentile(b,97.5):+.3f}] p={max(p,1/2000):.4f}"
S = {r: load_signed(r) for r in READERS6}
flip = {r: {q: np.array([f["del_flip"] > 0 for f in S[r][q]["fragments"]], float) for q in qs} for r in READERS6}
out = {}
for name, path in {"openai-gpt-4.1-mini": "inputs_e6/e7_loo_gpt.jsonl", "gemini-gemini-3.5-flash-lite": "inputs_e6/e7_loo_gemini.jsonl"}.items():
    F = {r["question_group"]: r for r in jl(REPRO / path)}; donors = [o for o in READERS6 if o != name]
    A = {k: np.full(len(qs), np.nan) for k in ["own", "tr", "own+tr", "cont_fresh", "cont+own"] + donors}
    for qi, q in enumerate(qs):
        f = F[q]; g = pools[q]["gold_idxs"]; cfB = f["full_metrics"]["cover"]; y = (np.array([x["cover"] for x in f["delete_metrics"]]) < cfB)[g]
        if not 0 < y.sum() < len(y): continue
        tr = np.mean([flip[o][q] for o in donors], 0); c = contains(f["full_answer"], pools[q]["fragments"])
        A["own"][qi] = auc(y, flip[name][q][g]); A["tr"][qi] = auc(y, tr[g]); A["own+tr"][qi] = auc(y, (flip[name][q] + tr)[g])
        A["cont_fresh"][qi] = auc(y, c[g]); A["cont+own"][qi] = auc(y, (c * 10 + flip[name][q])[g])
        for o in donors: A[o][qi] = auc(y, flip[o][q][g])
    sf = [o for o in donors if FAMILY(o) == FAMILY(name)]; of = [o for o in donors if FAMILY(o) != FAMILY(name)]
    one = np.nanmean(np.stack([A[o] for o in donors]), 0)
    r = {"n": int((~np.isnan(A["own"])).sum()), "own_earlier_label": m(A["own"]), "consensus_5": m(A["tr"]), "own+consensus": m(A["own+tr"]),
         "own_answer_containment(fresh answer)": m(A["cont_fresh"]), "containment_then_own_label": m(A["cont+own"]),
         "single_donor": {o: m(A[o]) for o in donors}, "own - mean single donor": m(A["own"] - one), "own - consensus_5": m(A["own"] - A["tr"]),
         "(own+consensus) - consensus_5": m(A["own+tr"] - A["tr"]), "own - containment": m(A["own"] - A["cont_fresh"]), "(containment then own) - containment": m(A["cont+own"] - A["cont_fresh"])}
    if sf: r["own - mean same-family single donor"] = m(A["own"] - np.nanmean(np.stack([A[o] for o in sf]), 0))
    r["own - mean other-family single donor"] = m(A["own"] - np.nanmean(np.stack([A[o] for o in of]), 0))
    out[name] = r; print(name, json.dumps(r, indent=1))
json.dump(out, open(HERE / "a3_specificity.json", "w"), indent=1)
