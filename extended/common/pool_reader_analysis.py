"""Report for one reader on the datasets' pools (used by E3a, E3b): accuracy, roles, within-gold AUC, harm audit A->B."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rlib import REPRO, WORK
from alib import auc, nm, nmd, md, mc, f, f3, role_arrays, role_names, audit, audit_summary, Judge
from cfa_lib import metrics, normalize, boot_indices, load_signed
from e6_lib import contains, READERS6
from harm97 import rules


def analyze(name, qs, P, A_full, A_dels, B_full=None, B_del=None, extra=None, judge_dump=None):
    """A_full[q] -> answer; A_dels[q] -> list of answers; B_full[q] -> answer; B_del(q, i) -> answer."""
    bge = json.load(open(REPRO / "outputs/e3_bge_reranker_scores.json"))["scores"]; S = {r: load_signed(r) for r in READERS6}
    ds = np.array([P[q]["dataset"] for q in qs]); bi = boot_indices(ds, B=2000, seed=0); out = {"reader": name, "n_questions": len(qs), **(extra or {})}
    acc = {k: np.array([metrics(A_full[q], P[q]["golds"])[k] for q in qs]) for k in ("cover", "em", "f1")}
    out["full_accuracy_A"] = {k: mc(v, bi) for k, v in acc.items()}
    roles = {}; per = {k: [] for k in ("transfer", "anscont", "bge")}; per_all = {k: [] for k in per}; rc = {}; sup_noans = [0, 0]; harm_nowrong = [0, 0]; R = {}; nharm_q = 0
    for q in qs:
        p = P[q]; fr = p["fragments"]; m = len(fr); cf, dc, ch = role_arrays(A_full[q], A_dels[q], p["golds"]); rn = role_names(cf, dc, ch); roles[q] = rn
        for r in rn: rc[r] = rc.get(r, 0) + 1
        gold = np.array([x["is_gold"] for x in fr], bool); y = rn == "supporting"
        sc = {"transfer": np.array([np.mean([S[o][q]["fragments"][i]["del_flip"] for o in READERS6]) for i in range(m)]), "anscont": contains(A_full[q], fr), "bge": np.array(bge[q], float)}
        for k in per: per[k].append(auc(y[gold], sc[k][gold])); per_all[k].append(auc(y, sc[k]))
        ac = sc["anscont"] > 0.5; sup_noans[0] += int((y & ~ac).sum()); sup_noans[1] += int(y.sum())
        h = rn == "harmful"; harm_nowrong[0] += int((h & ~ac).sum()); harm_nowrong[1] += int(h.sum()); nharm_q += bool(h.any())
        R[q] = rules(name, q, {"cf": cf, "dc": dc, "ans": A_full[q]}, p, np.array(bge[q], float))
    out["role_counts"] = rc; out["questions_with_harmful"] = nharm_q
    out["supporting_without_reader_answer"] = f"{sup_noans[0]}/{sup_noans[1]}"; out["harmful_without_wrong_answer"] = f"{harm_nowrong[0]}/{harm_nowrong[1]}"
    out["within_gold_auc_supporting"] = {k: nm(v, bi) for k, v in per.items()}; out["within_pool_auc_supporting"] = {k: nm(v, bi) for k, v in per_all.items()}
    out["within_gold_auc_diff"] = {"transfer-bge": nmd(per["transfer"], per["bge"], bi), "transfer-anscont": nmd(per["transfer"], per["anscont"], bi)}
    print(f"== {name}: n={len(qs)} cover-EM {f(out['full_accuracy_A']['cover'])} EM {f(out['full_accuracy_A']['em'])} F1 {f(out['full_accuracy_A']['f1'])}")
    print("   roles", rc, "| questions with harmful", nharm_q, "| supporting w/o answer", out["supporting_without_reader_answer"], "| harmful w/o wrong answer", out["harmful_without_wrong_answer"])
    print("   within-gold AUC supporting:", {k: f3(v) for k, v in out["within_gold_auc_supporting"].items()})
    print("   within-pool AUC supporting:", {k: f3(v) for k, v in out["within_pool_auc_supporting"].items()})
    print("   diffs:", {k: f(v, 3) for k, v in out["within_gold_auc_diff"].items()})
    if B_full is not None:
        same = np.array([normalize(A_full[q]) == normalize(B_full[q]) for q in qs]); cs = np.array([metrics(A_full[q], P[q]["golds"])["cover"] == metrics(B_full[q], P[q]["golds"])["cover"] for q in qs])
        out["A_vs_B_full"] = {"answer_same_normalized": float(same.mean()), "cover_agree": float(cs.mean()), "cover_B": float(np.mean([metrics(B_full[q], P[q]["golds"])["cover"] for q in qs]))}
        print("   A vs B full:", out["A_vs_B_full"])
        J = Judge(WORK); need = []
        kinds = {"cover": lambda q, a: metrics(a, P[q]["golds"])["cover"], "em": lambda q, a: metrics(a, P[q]["golds"])["em"]}
        for q in qs:
            need.append((q, B_full[q])); need += [(q, B_del(q, i)) for k in ("HARM", "CONT", "RANDM") for i in R[q][k]]
        if all(J.has(q, a) for q, a in need): kinds["J1&J2"] = J.both
        if all(J.has23(q, a) for q, a in need): kinds["J2&J3"] = J.both23
        if "J1&J2" not in kinds and "J2&J3" not in kinds and judge_dump:
            with open(judge_dump, "w") as fh:
                for q, a in need: fh.write(json.dumps({"q": q, "a": a}, ensure_ascii=False) + "\n")
            print("   judge labels missing; wrote", judge_dump)
        out["audit"] = {}
        for kn, fn in kinds.items():
            D, fire = audit(qs, bi, R, lambda q: fn(q, B_full[q]), lambda q, i: fn(q, B_del(q, i))); s = audit_summary([D], [fire], bi); out["audit"][kn] = s
            print(f"   audit[{kn}] HARM {f(s['HARM'],2)} CONT {f(s['CONT'],2)} RANDM {f(s['RANDM'],2)} | T1 {f(s['T1_HARM-CONT'],2)} | T2 {f(s['T2_HARM-RANDM'],2)} | fire {s['n_fire']} HARM fixed/broke {s['HARM_fixed']}/{s['HARM_broke']} CONT fixed/broke {s['CONT_fixed']}/{s['CONT_broke']}")
        # recurrence of the selected harmful passage
        hq = [q for q in qs if R[q]["HARM"]]
        rec = sum(metrics(B_del(q, R[q]["HARM"][0]), P[q]["golds"])["cover"] > metrics(B_full[q], P[q]["golds"])["cover"] for q in hq)
        wrongB = sum(metrics(B_full[q], P[q]["golds"])["cover"] == 0 for q in hq)
        out["selected_harm_recurs_in_B"] = f"{rec}/{len(hq)}"; out["harm_q_with_B_full_wrong"] = wrongB; print("   selected harmful passage harmful again in B:", out["selected_harm_recurs_in_B"], "| B full wrong on", wrongB)
    return out
