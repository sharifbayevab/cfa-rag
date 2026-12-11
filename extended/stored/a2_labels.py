"""Analysis 2 (stored outputs only): judge-equivalent changes by role, cover-EM edge cases;
own single-run label vs donor consensus as predictors of the fresh supporting role; stored open-corpus cells."""
import json, sys, re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
HERE = Path(__file__).resolve().parent
REPRO = HERE.parents[2] / "experiments/repro"
sys.path.insert(0, str(REPRO))
from cfa_lib import boot_indices, jl, load_pools, load_signed, metrics, normalize
from e6_lib import READERS6, contains
pools = load_pools(); qs = sorted(pools); ds = np.array([pools[q]["dataset"] for q in qs]); bi = boot_indices(ds, 2000, 0)
OUT = {}

# ---- judge-equivalent changes
E1 = {r["question_group"]: r for r in jl(REPRO / "inputs_e1/e1_loo.jsonl")}
J = json.load(open(REPRO / "outputs/e5_equivalence_judge.json"))["pairs"]
role_all = Counter(); role_eq = Counter(); yn = Counter(); ex = []
for p in J:
    if not p["changed_by_rule"]: continue
    q, i = p["pair_id"].rsplit("|", 1); r = E1[q]; i = int(i)
    cf = r["full_metrics"]["cover"]; dc = r["delete_metrics"][i]["cover"]
    role = "supporting" if dc < cf else "harmful" if dc > cf else ("brittle_correct" if cf == 1 else "brittle_wrong")
    role_all[role] += 1
    if p["judge_different"] == 0:
        role_eq[role] += 1; ex.append((role, p["answer_full"], p["answer_deleted"], r["golds"][0]))
    a, b = normalize(p["answer_full"]), normalize(p["answer_deleted"])
    isyn = lambda s: s.split()[:1] in (["yes"], ["no"])
    if isyn(a) or isyn(b): yn[(role, "judge_same" if p["judge_different"] == 0 else "judge_diff")] += 1
OUT["judge_equiv"] = {"changed_pairs": sum(role_all.values()), "by_role": dict(role_all), "judge_equivalent_by_role": dict(role_eq),
               "share_equiv": {k: f"{role_eq[k]}/{role_all[k]}" for k in role_all}, "yes_no_pairs": {str(k): v for k, v in yn.items()}}
print("judge_equiv", json.dumps(OUT["judge_equiv"], indent=1))
for e in ex: print("   EQUIV", e)

# cover-EM edge cases over all Qwen3-4B (HF) LOO answers and the six signed readers: yes/no gold, hedged/negated predictions that still score cover=1
def edge(ans_gold_pairs):
    c = Counter()
    for ans, golds in ans_gold_pairs:
        n = normalize(ans); g = [normalize(x) for x in golds]; cov = any(x and x in n for x in g)
        c["n"] += 1; c["cover1"] += cov
        if any(x in ("yes", "no") for x in g):
            c["gold_yesno"] += 1
            if cov and not (n.split()[:1] == [g[0]]): c["gold_yesno_cover1_not_leading"] += 1
            if "yes" in n.split() and "no" in n.split(): c["both_yes_and_no_in_pred"] += 1
        if cov and re.search(r"\b(not|never|neither|nor|cannot|unknown|unclear|either|or)\b", n) and not any(re.search(r"\b(not|never|neither|nor|or)\b", x) for x in g): c["cover1_with_negation_or_alternative_word"] += 1
        if cov and len(n.split()) > 3 * max(len(x.split()) for x in g) + 3: c["cover1_long_pred"] += 1
    return dict(c)
pairs = []
for r in READERS6:
    S = load_signed(r)
    for q in qs:
        s = S[q]; pairs.append((s["full"]["answer"], s["golds"])); pairs += [(f["delete"]["answer"], s["golds"]) for f in s["fragments"]]
OUT["coverEM_edge_signed_grid"] = edge(pairs); print("cover-EM edge cases, signed grid (6 readers, full + all deletions):", OUT["coverEM_edge_signed_grid"])

# ---- predict the FRESH supporting role (run B) among gold passages: own earlier single-run label vs consensus of other readers
def auc(y, s):
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
S = {r: load_signed(r) for r in READERS6}
V = {r: {q: {"cf": S[r][q]["full"]["cover"], "dc": np.array([f["delete"]["cover"] for f in S[r][q]["fragments"]]), "flip": np.array([f["del_flip"] > 0 for f in S[r][q]["fragments"]], float)} for q in qs} for r in READERS6}
fresh = {"openai-gpt-4.1-mini": "inputs_e6/e7_loo_gpt.jsonl", "gemini-gemini-3.5-flash-lite": "inputs_e6/e7_loo_gemini.jsonl"}
res = {}
for name, path in fresh.items():
    F = {r["question_group"]: r for r in jl(REPRO / path)}; donors = [o for o in READERS6 if o != name]
    A = {k: np.full(len(qs), np.nan) for k in ("own_old_flip", "own_old_sup", "transfer_flip", "transfer_sup", "one_donor_mean", "own+transfer")}
    agree = []; ties = {"own": [], "tr": []}
    for qi, q in enumerate(qs):
        f = F[q]; g = pools[q]["gold_idxs"]; cfB = f["full_metrics"]["cover"]; dcB = np.array([m["cover"] for m in f["delete_metrics"]]); y = (dcB < cfB)[g]
        own = V[name][q]; tr = np.mean([V[o][q]["flip"] for o in donors], 0)
        agree.append(np.mean(own["flip"] == np.array(f["delete_changes"], float)))
        if 0 < y.sum() < len(y):
            A["own_old_flip"][qi] = auc(y, own["flip"][g]); A["own_old_sup"][qi] = auc(y, (own["dc"] < own["cf"])[g].astype(float))
            A["transfer_flip"][qi] = auc(y, tr[g]); A["transfer_sup"][qi] = auc(y, np.mean([(V[o][q]["dc"] < V[o][q]["cf"]) for o in donors], 0)[g])
            A["one_donor_mean"][qi] = np.mean([auc(y, V[o][q]["flip"][g]) for o in donors]); A["own+transfer"][qi] = auc(y, (own["flip"] + tr)[g])
            ties["own"].append(len(set(own["flip"][g])) == 1); ties["tr"].append(len(set(np.round(tr[g], 6))) == 1)
    def m(a):
        ok = ~np.isnan(a); b = np.array([np.nanmean(a[i]) for i in bi]); return f"{np.nanmean(a):.3f} [{np.percentile(b,2.5):.3f}, {np.percentile(b,97.5):.3f}]"
    d = A["transfer_flip"] - A["own_old_flip"]; d1 = A["transfer_flip"] - A["one_donor_mean"]
    res[name] = {"n_eligible": int((~np.isnan(A["own_old_flip"])).sum()), **{k: m(v) for k, v in A.items()}, "transfer-own_old": m(d), "transfer(5 donors)-single donor avg": m(d1),
                 "old_vs_fresh_label_agreement": float(np.mean(agree)), "gold_all_tied_share_own": float(np.mean(ties["own"])), "gold_all_tied_share_transfer": float(np.mean(ties["tr"]))}
    print("\nown_vs_consensus", name, json.dumps(res[name], indent=1))
OUT["own_vs_consensus"] = res

# ---- stored open-corpus-lite cells (hybrid BM25+dense retrieval from a pooled corpus), GPT-4.1-mini
oc = Counter()
for d in ("hotpotqa", "2wiki", "musique"):
    for r in jl(REPRO / f"inputs_signed/signed_oc_{d}_openai-gpt-4.1-mini_n150_r0.jsonl"):
        cf = r["full"]["cover"]; fr = r["fragments"]; oc["q"] += 1; oc["correct_full"] += cf; oc["pool"] += len(fr); oc["gold_in_pool"] += sum(f["is_gold"] for f in fr)
        oc["q_any_gold"] += any(f["is_gold"] for f in fr)
        for f in fr:
            dc = f["delete"]["cover"]; ch = f["del_flip"] > 0
            oc["changed"] += ch; oc["supporting"] += dc < cf; oc["harmful"] += dc > cf; oc["harmful_gold"] += (dc > cf) and f["is_gold"]; oc["supporting_gold"] += (dc < cf) and f["is_gold"]
        oc["q_with_harm"] += any(f["delete"]["cover"] > cf for f in fr)
OUT["open_corpus_lite_gpt41mini"] = dict(oc); print("\nopen-corpus-lite GPT-4.1-mini:", dict(oc))
json.dump(OUT, open(HERE / "a2_labels.json", "w"), indent=1, ensure_ascii=False, default=str)
