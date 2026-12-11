"""E2 analysis.  python3 e2_analyze.py [--audit]"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common")); sys.path.insert(0, str(HERE))
from rlib import load_cache, sel_del, jl, WORK
from cfa_lib import metrics, normalize, boot_indices, holm
from e6_lib import contains
from alib import auc, nm, nmd, md, mc, f, f3, role_names, audit, audit_summary, Judge
from e2_run import READERS, BUDGETS, pools, view, rules, selections, CACHE
AUDIT = "--audit" in sys.argv
P = pools(); qs = sorted(P); ds = np.array([P[q]["dataset"] for q in qs]); bi = boot_indices(ds, 2000, 0)
rep = json.load(open(HERE / "retrieval_report.json")); ansb = np.array([r["answerable_pool"] for r in rep["per_question"]], bool); assert [r["q"] for r in rep["per_question"]] == qs
OUT = {"retrieval": rep["meta"]["summary"], "readers": {}}
C = {r: load_cache(CACHE(r)) for r in READERS}; V = {r: {q: view(C[r], r, q, P[q]) for q in qs} for r in READERS}
Ds = {}; Fs = {}; J = Judge(WORK); need = []
for r in READERS:
    HAVE_B = [r, "B", qs[0], list(range(10))] in C[r]
    o = {}; acc = {k: np.array([metrics(V[r][q]["ans"], P[q]["golds"])[k] for q in qs]) for k in ("cover", "em", "f1")}
    o["full_all"] = {k: mc(v, bi) for k, v in acc.items()}; o["full_answerable_slice"] = {k: float(v[ansb].mean() * 100) for k, v in acc.items()}; o["full_unanswerable_slice"] = {k: float(v[~ansb].mean() * 100) for k, v in acc.items()}
    rc = {}; per = {k: [] for k in ("transfer", "anscont", "bge")}; per_ev = {k: [] for k in per}; sn = [0, 0]; hn = [0, 0]; hq = 0; sq = 0
    for q in qs:
        fr = P[q]["fragments"]; v = V[r][q]; rn = role_names(v["cf"], v["dc"], v["change"] > 0)
        for x in rn: rc[x] = rc.get(x, 0) + 1
        y = rn == "supporting"; ev = np.array([x["is_gold"] for x in fr], bool); ac = contains(v["ans"], fr)
        sc = {"transfer": np.mean([V[o2][q]["change"] for o2 in READERS if o2 != r], axis=0), "anscont": ac, "bge": np.array([x["bge"] for x in fr])}
        for k in per: per[k].append(auc(y, sc[k])); per_ev[k].append(auc(y[ev], sc[k][ev]))
        sn[0] += int((y & (ac < 0.5)).sum()); sn[1] += int(y.sum()); h = rn == "harmful"; hn[0] += int((h & (ac < 0.5)).sum()); hn[1] += int(h.sum()); hq += bool(h.any()); sq += bool(y.any())
    o["role_counts"] = rc; o["questions_with_harmful"] = hq; o["questions_with_supporting"] = sq; o["supporting_without_reader_answer"] = f"{sn[0]}/{sn[1]}"; o["harmful_without_wrong_answer"] = f"{hn[0]}/{hn[1]}"
    o["auc_supporting_within_pool"] = {k: nm(v, bi) for k, v in per.items()}; o["auc_supporting_within_evidence"] = {k: nm(v, bi) for k, v in per_ev.items()}
    o["auc_diff_within_pool"] = {"transfer-bge": nmd(per["transfer"], per["bge"], bi), "transfer-anscont": nmd(per["transfer"], per["anscont"], bi), "anscont-bge": nmd(per["anscont"], per["bge"], bi)}
    print(f"\n== {r}: full cover {f(o['full_all']['cover'])} EM {f(o['full_all']['em'])} F1 {f(o['full_all']['f1'])} | answerable slice {o['full_answerable_slice']['cover']:.1f} (n={ansb.sum()}) other {o['full_unanswerable_slice']['cover']:.1f}")
    print("   roles", rc, "| q with harmful", hq, "| q with supporting", sq, "| supporting w/o answer", o["supporting_without_reader_answer"], "| harmful w/o wrong answer", o["harmful_without_wrong_answer"])
    print("   AUC supporting within pool:", {k: f3(v) for k, v in o["auc_supporting_within_pool"].items()}); print("   AUC within evidence passages:", {k: f3(v) for k, v in o["auc_supporting_within_evidence"].items()})
    print("   AUC diffs:", {k: f(v, 3) for k, v in o["auc_diff_within_pool"].items()})
    # selection
    if [r, "S", qs[0], selections(P, V, r, qs[0])[0]["bge_tok256"]] in C[r]:
        cov = {}; tok = {}; emm = {}
        for q in qs:
            sels, tk, fulltok = selections(P, V, r, q)
            for k, s in sels.items():
                mm = metrics(C[r][[r, "S", q, s]], P[q]["golds"]); cov.setdefault(k, []).append(mm["cover"]); emm.setdefault(k, []).append(mm["em"]); tok.setdefault(k, []).append(tk[k])
            tok.setdefault("full", []).append(fulltok)
        arm = lambda a: np.mean([cov[f"{a}_tok{B}"] for B in BUDGETS], axis=0)
        o["selection"] = {"per_budget": {k: {"cover": mc(v, bi), "em": float(np.mean(emm[k]) * 100), "tokens": float(np.mean(tok[k]))} for k, v in cov.items()}, "full_tokens": float(np.mean(tok["full"])),
                          "mean_over_budgets": {a: mc(arm(a), bi) for a in ("bge", "anscont", "cfa_exact", "cfa_transfer")}}
        fam = {"cfa_transfer-bge": md(arm("cfa_transfer"), arm("bge"), bi), "cfa_transfer-anscont": md(arm("cfa_transfer"), arm("anscont"), bi), "cfa_exact-bge": md(arm("cfa_exact"), arm("bge"), bi), "cfa_exact-anscont": md(arm("cfa_exact"), arm("anscont"), bi)}
        adj = holm({k: v["p"] for k, v in fam.items()})
        for k in fam: fam[k]["p_holm"] = adj[k]
        fam["anscont-bge"] = md(arm("anscont"), arm("bge"), bi)
        for a in ("bge", "anscont", "cfa_exact", "cfa_transfer"): fam[f"{a}-full"] = md(arm(a), acc["cover"], bi); fam[f"{a}@768-full"] = md(cov[f"{a}_tok768"], acc["cover"], bi)
        o["selection"]["contrasts"] = fam
        print("   selection mean over budgets:", {a: f(v) for a, v in o["selection"]["mean_over_budgets"].items()}, "| full tokens", round(o["selection"]["full_tokens"]))
        print("   per budget cover:", {k: round(v["cover"]["est"], 1) for k, v in sorted(o["selection"]["per_budget"].items())})
        print("   contrasts:", {k: f(v) for k, v in fam.items()})
    # audit
    if AUDIT and HAVE_B:
        R = {q: rules(r, q, V[r][q], P[q]) for q in qs}; m = 10
        Bf = {q: C[r][[r, "B", q, list(range(m))]] for q in qs}; Bd = lambda q, i, r=r: C[r][[r, "B", q, sel_del(m, i)]]
        same = np.mean([normalize(Bf[q]) == normalize(V[r][q]["ans"]) for q in qs]); cagree = np.mean([metrics(Bf[q], P[q]["golds"])["cover"] == V[r][q]["cf"] for q in qs])
        o["A_vs_B_full"] = {"answer_same_normalized": float(same), "cover_agree": float(cagree)}
        hqs = [q for q in qs if R[q]["HARM"]]; rec = sum(metrics(Bd(q, R[q]["HARM"][0]), P[q]["golds"])["cover"] > metrics(Bf[q], P[q]["golds"])["cover"] for q in hqs)
        o["selected_harm_recurs_in_B"] = f"{rec}/{len(hqs)}"; o["harm_passage_is_evidence"] = f"{sum(P[q]['fragments'][R[q]['HARM'][0]]['is_gold'] for q in hqs)}/{len(hqs)}"
        o["audit"] = {}
        for q in qs:
            need.append((q, Bf[q])); need += [(q, Bd(q, i)) for k in R[q] for i in R[q][k]]
        kinds = {"cover": lambda q, a: metrics(a, P[q]["golds"])["cover"], "em": lambda q, a: metrics(a, P[q]["golds"])["em"]}
        if all(J.has23(q, a) for q in qs for a in [Bf[q]] + [Bd(q, i) for k in R[q] for i in R[q][k]]): kinds["J2&J3"] = J.both23
        for kn, fn in kinds.items():
            D, fire = audit(qs, bi, R, lambda q: fn(q, Bf[q]), lambda q, i: fn(q, Bd(q, i))); Ds.setdefault(kn, []).append(D); Fs.setdefault(kn, []).append(fire); s = audit_summary([D], [fire], bi); o["audit"][kn] = s
            print(f"   audit[{kn}] HARM {f(s['HARM'],2)} CONT {f(s['CONT'],2)} RANDM {f(s['RANDM'],2)} | T1 {f(s['T1_HARM-CONT'],2)} | T2 {f(s['T2_HARM-RANDM'],2)} | fire {s['n_fire']} HARM fixed/broke {s['HARM_fixed']}/{s['HARM_broke']} CONT {s['CONT_fixed']}/{s['CONT_broke']}")
        print("   A vs B:", o["A_vs_B_full"], "| selected harm recurs", o["selected_harm_recurs_in_B"], "| harm passage is evidence", o["harm_passage_is_evidence"])
    OUT["readers"][r] = o
if AUDIT:
    OUT["audit_pooled"] = {}
    for kn in Ds:
        if len(Ds[kn]) == len(READERS):
            s = audit_summary(Ds[kn], Fs[kn], bi); OUT["audit_pooled"][kn] = s
            print(f"\nPOOLED audit[{kn}] HARM {f(s['HARM'],2)} CONT {f(s['CONT'],2)} RANDM {f(s['RANDM'],2)} | T1 {f(s['T1_HARM-CONT'],2)} | T2 {f(s['T2_HARM-RANDM'],2)} | fire {s['n_fire']} HARM fixed/broke {s['HARM_fixed']}/{s['HARM_broke']} CONT {s['CONT_fixed']}/{s['CONT_broke']}")
    with open(HERE / "e2_judge_items.jsonl", "w") as fh:
        for q, a in need: fh.write(json.dumps({"q": q, "a": a}, ensure_ascii=False) + "\n")
json.dump(OUT, open(HERE / "e2_results.json", "w"), indent=1)
