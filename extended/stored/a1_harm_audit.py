"""Analysis 1: harmful-passage audit facts from STORED outputs only (no API calls).
Covers Gemini-3.1-flash-lite, GPT-4.1 A/B agreement, recurrence and freshness, the sheet of the
97 pairs with stricter metrics, and the shared subset, gold status and gold-matched control.
Reads experiments/repro read-only; writes only into this folder."""
import csv, hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REPRO = HERE.parents[2] / "experiments/repro"
sys.path.insert(0, str(REPRO))
from cfa_lib import boot_indices, jl, load_pools, load_signed, metrics, normalize, token_f1
from e6_lib import contains

K = 3
pools = load_pools(); qs = sorted(pools); ds = np.array([pools[q]["dataset"] for q in qs])
bge = json.load(open(REPRO / "outputs/e3_bge_reranker_scores.json"))["scores"]
bi = boot_indices(ds, B=2000, seed=0)
cache = {}; rows = jl(REPRO / "outputs/c1_confirm_answers.jsonl")
for r in rows: cache[(r["reader"], r["run"], r["q"], tuple(r["sel"]))] = r["answer"]
OUT = {}

def ci(a):
    a = np.asarray(a, float); b = a[bi].mean(1); return f"{a.mean()*100:+.2f} [{np.percentile(b,2.5)*100:+.2f}, {np.percentile(b,97.5)*100:+.2f}]"

def rules(reader, q, v, p, b):  # verbatim logic of c1_confirm.rules
    fr = p["fragments"]; m = len(fr); harm = v["dc"] > v["cf"]; wrong = v["cf"] == 0
    gold = np.array([f["is_gold"] for f in fr], bool)
    out = {"HARM": [], "CONT": [], "RANDM": [], "RANDA": []}
    rng = np.random.default_rng(int(hashlib.sha256(f"c1confirm|{reader}|{q}".encode()).hexdigest()[:16], 16))
    if harm.any():
        c = np.where(harm)[0]; out["HARM"] = [int(c[np.argmin(b[c])])]
        cand = sorted(int(i) for i in range(m) if not gold[i] and not harm[i]) or sorted(int(i) for i in range(m) if not harm[i])
        out["RANDM"] = [int(x) for x in rng.permutation(cand)[:K]]
    cont = contains(v["ans"], fr) * wrong
    if cont.max() > 0.5:
        c = np.where(cont > 0.5)[0]; out["CONT"] = [int(c[np.argmin(b[c])])]
    if wrong: out["RANDA"] = [int(rng.integers(m))]
    return out

sd = lambda m, i: tuple(j for j in range(m) if j != i)

# ---------- Gemini-3.1-flash-lite
G = "gemini-gemini-3.1-flash-lite"
gq = sorted({k[2] for k in cache if k[0] == G and k[1] == "A"})
full_same = sum(normalize(cache[(G, "A", q, tuple(range(len(pools[q]["fragments"]))))]) == normalize(cache[(G, "B", q, tuple(range(len(pools[q]["fragments"]))))]) for q in gq)
full_same_raw = sum(cache[(G, "A", q, tuple(range(len(pools[q]["fragments"]))))] == cache[(G, "B", q, tuple(range(len(pools[q]["fragments"]))))] for q in gq)
bk = [k for k in cache if k[0] == G and k[1] == "B"]
both = [k for k in bk if (G, "A", k[2], k[3]) in cache]
same_all = sum(normalize(cache[k]) == normalize(cache[(G, "A", k[2], k[3])]) for k in both)
raw_all = sum(cache[k] == cache[(G, "A", k[2], k[3])] for k in both)
OUT["gemini31"] = {"questions": len(gq), "full_same_normalized": full_same, "full_same_raw_string": full_same_raw, "runB_contexts": len(bk), "runB_contexts_also_in_A": len(both),
               "B_equals_A_normalized_all_contexts": same_all, "B_equals_A_raw_all_contexts": raw_all}
print("gemini31", OUT["gemini31"])

# ---------- confirmatory readers
sheet = []; res = {}
for reader in ("openai-gpt-4o-mini", "openai-gpt-4.1"):
    S = load_signed(reader); n = len(qs)
    D = {k: np.zeros(n) for k in ("HARM", "CONT", "RANDM")}; fire = {k: np.zeros(n, bool) for k in D}
    info = []
    for qi, q in enumerate(qs):
        s = S[q]; p = pools[q]; m = len(p["fragments"]); sf = s["fragments"]
        v = {"cf": s["full"]["cover"], "dc": np.array([f["delete"]["cover"] for f in sf]), "ans": s["full"]["answer"]}
        R = rules(reader, q, v, p, np.array(bge[q], float))
        if not (R["HARM"] or R["CONT"]): continue
        fk = (reader, "B", q, tuple(range(m)))
        if fk not in cache: continue
        fullB = cache[fk]; cb = metrics(fullB, p["golds"])["cover"]
        for k in D:
            if R[k]:
                D[k][qi] = np.mean([metrics(cache[(reader, "B", q, sd(m, i))], p["golds"])["cover"] - cb for i in R[k]]); fire[k][qi] = True
        gold = [f["is_gold"] for f in p["fragments"]]
        rec = {"q": q, "qi": qi, "harm": R["HARM"], "cont": R["CONT"], "cfA": v["cf"], "cfB": cb, "fullA": v["ans"], "fullB": fullB,
               "sameAB": normalize(fullB) == normalize(v["ans"])}
        if R["HARM"]:
            i = R["HARM"][0]; ansB = cache[(reader, "B", q, sd(m, i))]; mb = metrics(ansB, p["golds"]); mf = metrics(fullB, p["golds"])
            rec.update({"harm_gold": bool(gold[i]), "harm_delB": ansB, "dcB": mb["cover"], "emB_full": mf["em"], "emB_del": mb["em"], "f1B_full": mf["f1"], "f1B_del": mb["f1"],
                        "harm_contains_wrongA": bool(contains(v["ans"], p["fragments"])[i] > 0.5), "delA_ans": sf[i]["delete"]["answer"],
                        "n_harm_A": int((v["dc"] > v["cf"]).sum())})
            sheet.append({"reader": reader, "q": q, "question": p["question"], "golds": " | ".join(p["golds"]), "before": fullB, "after": ansB,
                          "coverEM_before": mf["cover"], "coverEM_after": mb["cover"]})
        if R["CONT"]:
            j = R["CONT"][0]; rec["cont_gold"] = bool(gold[j]); rec["cont_dB"] = metrics(cache[(reader, "B", q, sd(m, j))], p["golds"])["cover"] - cb
        info.append(rec)
    H = [r for r in info if r["harm"]]; C = [r for r in info if r["cont"]]; both = [r for r in H if r["cont"]]
    o = {"n_generated_questions": len(info), "A_vs_B_full_same_normalized": float(np.mean([r["sameAB"] for r in info])), "A_vs_B_cover_agree": float(np.mean([r["cfA"] == r["cfB"] for r in info])),
         "levels_pp_450": {k: ci(D[k]) for k in D}, "T1": ci(D["HARM"] - D["CONT"]), "T2": ci(D["HARM"] - D["RANDM"]),
         "harm_q": len(H), "cont_q": len(C), "both_q": len(both), "harm_only_q": len(H) - len(both), "cont_only_q": len(C) - len(both)}
    # recurrence of the selected harmful passage in run B
    fixed = [r for r in H if r["cfB"] == 0 and r["dcB"] == 1]; wrongB = [r for r in H if r["cfB"] == 0]
    o["selected_harm_recurs_in_B"] = f"{len(fixed)}/{len(H)} = {len(fixed)/len(H):.3f}"; o["...given_B_full_wrong"] = f"{len(fixed)}/{len(wrongB)} = {len(fixed)/len(wrongB):.3f}"
    o["B_full_already_correct"] = sum(r["cfB"] == 1 for r in H); o["broke"] = sum(r["cfB"] == 1 and r["dcB"] == 0 for r in H)
    o["B_del_answer_equals_A_del_answer"] = f"{sum(normalize(r['harm_delB']) == normalize(r['delA_ans']) for r in H)}/{len(H)}"
    # shared subset
    same_p = sum(r["harm"] == r["cont"] for r in both)
    o["shared_subset"] = {"n": len(both), "same_passage_chosen": same_p, "HARM_delta_pp": float(np.mean([r["dcB"] - r["cfB"] for r in both]) * 100),
                          "CONT_delta_pp": float(np.mean([r["cont_dB"] for r in both]) * 100),
                          "HARM_fixed": sum(r["dcB"] - r["cfB"] > 0 for r in both), "CONT_fixed": sum(r["cont_dB"] > 0 for r in both),
                          "different_passage_n": len(both) - same_p,
                          "diffpass_HARM_fixed": sum(r["dcB"] - r["cfB"] > 0 for r in both if r["harm"] != r["cont"]), "diffpass_CONT_fixed": sum(r["cont_dB"] > 0 for r in both if r["harm"] != r["cont"])}
    ho = [r for r in H if not r["cont"]]; co = [r for r in C if not r["harm"]]
    o["harm_only"] = {"n": len(ho), "fixed": sum(r["dcB"] - r["cfB"] > 0 for r in ho)}
    o["cont_only"] = {"n": len(co), "fixed": sum(r["cont_dB"] > 0 for r in co), "broke": sum(r["cont_dB"] < 0 for r in co), "A_full_wrong_but_no_harm_label": len(co)}
    # gold status
    hg = [r for r in H if r["harm_gold"]]; hn = [r for r in H if not r["harm_gold"]]
    o["harm_selected_gold"] = f"{len(hg)}/{len(H)}"; o["harm_gold_fixed"] = f"{sum(r['dcB']-r['cfB']>0 for r in hg)}/{len(hg)}"; o["harm_nongold_fixed"] = f"{sum(r['dcB']-r['cfB']>0 for r in hn)}/{len(hn)}"
    o["harm_selected_contains_wrongA"] = f"{sum(r['harm_contains_wrongA'] for r in H)}/{len(H)}"
    o["cont_selected_gold"] = f"{sum(r['cont_gold'] for r in C)}/{len(C)}"
    mask = np.zeros(n, bool); mask[[r["qi"] for r in hn]] = True
    o["T2_matched_nongold_only_pp_450"] = ci((D["HARM"] - D["RANDM"]) * mask); o["HARM_nongold_only_pp_450"] = ci(D["HARM"] * mask)
    o["on_nongold_harm_q: HARM vs RANDM per-question pp"] = (float(D["HARM"][mask].mean() * 100), float(D["RANDM"][mask].mean() * 100))
    # stricter metrics on harm pairs
    o["strict"] = {"coverEM_fixed": sum(r["dcB"] > r["cfB"] for r in H), "EM_fixed": sum(r["emB_del"] > r["emB_full"] for r in H), "EM_broke": sum(r["emB_del"] < r["emB_full"] for r in H),
                   "F1_up_>=0.5": sum(r["f1B_del"] - r["f1B_full"] >= 0.5 for r in H), "F1_down_>=0.5": sum(r["f1B_full"] - r["f1B_del"] >= 0.5 for r in H),
                   "after_len_tokens_median": float(np.median([len(r["harm_delB"].split()) for r in H])), "after_len_tokens_max": int(max(len(r["harm_delB"].split()) for r in H)),
                   "fixed_after_has_or/not/hedge": sum(any(w in f" {r['harm_delB'].lower()} " for w in (" or ", " not ", " either ", " possibly ", " unknown ", " cannot ")) for r in H if r["dcB"] > r["cfB"]),
                   "fixed_after_longer_than_3x_gold": sum(len(normalize(r["harm_delB"]).split()) > 3 * max(len(normalize(g).split()) for g in pools[r["q"]]["golds"]) + 2 for r in H if r["dcB"] > r["cfB"])}
    res[reader] = o; D_all = D
    print("\n==", reader); print(json.dumps(o, indent=1, ensure_ascii=False))
OUT["confirmatory"] = res
fr = Counter((r["reader"], r["run"], "full" if len(r["sel"]) == len(pools[r["q"]]["fragments"]) else "deletion", r.get("model"), "usage" in r) for r in rows if r["run"] == "B")
print("\nGPT-4.1 freshness (run-B rows by type):"); [print("  ", k, v) for k, v in sorted(fr.items())]
OUT["gpt41_rows"] = {str(k): v for k, v in fr.items()}

# blinded sheet (97 pairs; order shuffled by hash; before/after randomly assigned to X/Y)
key = []
with open(HERE / "harm97_blinded_sheet.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "question", "reference_answers", "answer_X", "answer_Y", "X_correct(1/0)", "Y_correct(1/0)", "note"])
    for n_, s in enumerate(sorted(sheet, key=lambda s: hashlib.sha256((bytes.fromhex("6661626c653937").decode() + s["reader"] + s["q"]).encode()).hexdigest()), 1):
        flip = int(hashlib.sha256(("flip" + s["reader"] + s["q"]).encode()).hexdigest(), 16) % 2
        x, y = (s["after"], s["before"]) if flip else (s["before"], s["after"])
        w.writerow([n_, s["question"], s["golds"], x, y, "", "", ""]); key.append({"item": n_, "reader": s["reader"], "q": s["q"], "X_is": "after" if flip else "before",
                                                                                   "coverEM_before": s["coverEM_before"], "coverEM_after": s["coverEM_after"]})
json.dump(key, open(HERE / "harm97_blinded_key.json", "w"), indent=1)
print("\nsheet rows", len(sheet))

# ---------- exploratory readers: run B has full LOO -> gold-matched random control and shared subset
fresh = {"openai-gpt-4.1-mini": ("openai-gpt-4.1-mini", "inputs_e6/e7_loo_gpt.jsonl"), "gemini-gemini-3.5-flash-lite": ("gemini-gemini-3.5-flash-lite", "inputs_e6/e7_loo_gemini.jsonl"),
         "hf-qwen3-4b": ("ollama-qwen3-4b-instruct", "inputs_e1/e1_loo.jsonl")}
ex = {}
for name, (arun, path) in fresh.items():
    S = load_signed(arun); F = {r["question_group"]: r for r in jl(REPRO / path)}; n = len(qs)
    dH = np.zeros(n); dMatched = np.zeros(n); dNonHarmAny = np.zeros(n); hq = 0; hgold = 0; both = 0; samep = 0; dHs = []; dCs = []; nh_tot = 0; rec_all = 0; fullsame = 0
    hfix_gold = [0, 0]; hfix_ng = [0, 0]
    for qi, q in enumerate(qs):
        s = S[q]; p = pools[q]; fr_ = p["fragments"]; m = len(fr_); f = F[q]; b = np.array(bge[q], float)
        cfA = s["full"]["cover"]; dcA = np.array([x["delete"]["cover"] for x in s["fragments"]]); harm = dcA > cfA; gold = np.array([x["is_gold"] for x in fr_], bool)
        cfB = f["full_metrics"]["cover"]; dcB = np.array([x["cover"] for x in f["delete_metrics"]])
        fullsame += normalize(f["full_answer"]) == normalize(s["full"]["answer"])
        nh_tot += harm.sum(); rec_all += (harm & (dcB > cfB)).sum()
        cont = contains(s["full"]["answer"], fr_) * (cfA == 0); ci_ = int(np.where(cont > 0.5)[0][np.argmin(b[cont > 0.5])]) if cont.max() > 0.5 else -1
        if harm.any():
            c = np.where(harm)[0]; i = int(c[np.argmin(b[c])]); hq += 1; hgold += gold[i]; dH[qi] = dcB[i] - cfB
            t = hfix_gold if gold[i] else hfix_ng; t[1] += 1; t[0] += dcB[i] - cfB > 0
            cand = [j for j in range(m) if gold[j] == gold[i] and not harm[j]]  # same gold status, not labeled harmful: exact expectation over all candidates
            if cand: dMatched[qi] = float(np.mean(dcB[cand] - cfB))
            cand2 = [j for j in range(m) if not harm[j]]; dNonHarmAny[qi] = float(np.mean(dcB[cand2] - cfB)) if cand2 else 0
            if ci_ >= 0:
                both += 1; samep += ci_ == i; dHs.append(dcB[i] - cfB); dCs.append(dcB[ci_] - cfB)
    ex[name] = {"A_vs_B_full_same_normalized": fullsame / n, "harm_q": hq, "selected_harm_gold": int(hgold), "HARM_pp": ci(dH), "gold_matched_random_pp": ci(dMatched), "HARM-gold_matched_random": ci(dH - dMatched),
                "HARM-any_unlabeled_random": ci(dH - dNonHarmAny), "harm_label_recurrence_all": f"{int(rec_all)}/{int(nh_tot)} = {rec_all/nh_tot:.3f}",
                "fixed_gold": f"{hfix_gold[0]}/{hfix_gold[1]}", "fixed_nongold": f"{hfix_ng[0]}/{hfix_ng[1]}",
                "shared_subset": {"n": both, "same_passage": int(samep), "HARM_pp_per_q": float(np.mean(dHs) * 100), "CONT_pp_per_q": float(np.mean(dCs) * 100)}}
    print("\n==", name); print(json.dumps(ex[name], indent=1))
OUT["exploratory"] = ex
json.dump(OUT, open(HERE / "a1_harm_audit.json", "w"), indent=1, ensure_ascii=False, default=str)
