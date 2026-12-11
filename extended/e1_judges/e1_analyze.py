"""E1 + E1b analysis.  Reads the key (analysis only).  Output: e1_results.json, e1_llm_labels.csv (for later comparison with humans)."""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import jl, sel_del, load_cache
from harm97 import load, READERS, ratio_ci, fmt
from cfa_lib import metrics, normalize, boot_indices, holm
from e1_judge import parse, JUDGES
from sklearn.metrics import cohen_kappa_score

pools, qs, bge, cacheB, info = load(); qi = {q: i for i, q in enumerate(qs)}
ds = np.array([pools[q]["dataset"] for q in qs]); bi = boot_indices(ds, B=2000, seed=0)
key = {k["item"]: k for k in json.load(open(HERE.parent / "stored/harm97_blinded_key.json"))}
sheet = {int(r["item"]): r for r in csv.DictReader(open(HERE.parent / "stored/harm97_blinded_sheet.csv"))}
OUT = {}
# ---------- (a) pair format
lab = {}; bad = {}
for j in JUDGES:
    p = HERE / f"pairs_{j}.jsonl"
    if not p.exists(): continue
    lab[j] = {}; bad[j] = 0
    for r in jl(p):
        v = parse(r["answer"], ["X", "Y"])
        if v is None: bad[j] += 1; continue
        it = r["k"][2]; x_is_after = key[it]["X_is"] == "after"
        lab[j][it] = {"before": v[1] if x_is_after else v[0], "after": v[0] if x_is_after else v[1]}
print("unparsed", bad)
items = sorted(key)
maj = {it: {s: int(sum(lab[j][it][s] for j in lab if it in lab[j]) * 2 > sum(it in lab[j] for j in lab)) for s in ("before", "after")} for it in items}
lab["MAJ"] = maj
cov = {it: {"before": int(key[it]["coverEM_before"]), "after": int(key[it]["coverEM_after"])} for it in items}
em = {}
for it in items:
    r = sheet[it]; golds = r["reference_answers"].split(" | "); x_is_after = key[it]["X_is"] == "after"
    b, a = (r["answer_Y"], r["answer_X"]) if x_is_after else (r["answer_X"], r["answer_Y"])
    em[it] = {"before": int(metrics(b, golds)["em"]), "after": int(metrics(a, golds)["em"])}
def table(L):
    fix = [it for it in items if L[it]["before"] == 0 and L[it]["after"] == 1]; brk = [it for it in items if L[it]["before"] == 1 and L[it]["after"] == 0]
    cfix = [it for it in items if cov[it]["before"] == 0 and cov[it]["after"] == 1]; cbrk = [it for it in items if cov[it]["before"] == 1 and cov[it]["after"] == 0]
    by = {r: {"n": sum(key[it]["reader"] == r for it in items), "fixed": sum(key[it]["reader"] == r for it in fix), "broke": sum(key[it]["reader"] == r for it in brk)} for r in READERS}
    return {"corrections": len(fix), "regressions": len(brk), "before_correct": sum(L[it]["before"] for it in items), "after_correct": sum(L[it]["after"] for it in items),
            "coverEM_corrections_confirmed": f"{len(set(fix) & set(cfix))}/{len(cfix)}", "coverEM_regressions_confirmed": f"{len(set(brk) & set(cbrk))}/{len(cbrk)}",
            "corrections_not_in_coverEM": len(set(fix) - set(cfix)), "by_reader": by}
OUT["pairs"] = {j: table(lab[j]) for j in lab}; OUT["pairs"]["coverEM"] = table(cov); OUT["pairs"]["strictEM"] = table(em)
flat = lambda L: [L[it][s] for it in items for s in ("before", "after")]
names = list(lab) + ["coverEM", "strictEM"]; allv = {**lab, "coverEM": cov, "strictEM": em}
OUT["kappa_194_answers"] = {f"{a}~{b}": round(float(cohen_kappa_score(flat(allv[a]), flat(allv[b]))), 3) for i, a in enumerate(names) for b in names[i + 1:]}
OUT["agreement_194_answers"] = {f"{a}~{b}": round(float(np.mean(np.array(flat(allv[a])) == np.array(flat(allv[b])))), 3) for i, a in enumerate(names) for b in names[i + 1:]}
for k, v in OUT["pairs"].items(): print(k, {a: b for a, b in v.items() if a != "by_reader"}, v["by_reader"])
print("kappa", OUT["kappa_194_answers"])
# disagreements with cover-EM (for the write-up)
dis = []
for it in items:
    for s in ("before", "after"):
        if maj[it][s] != cov[it][s]:
            r = sheet[it]; x_is_after = key[it]["X_is"] == "after"; ans = r["answer_X"] if (s == "after") == x_is_after else r["answer_Y"]
            dis.append({"item": it, "side": s, "question": r["question"], "reference": r["reference_answers"], "answer": ans, "coverEM": cov[it][s], "majority": maj[it][s], **{j: lab[j][it][s] for j in JUDGES if j in lab and it in lab[j]}})
OUT["majority_vs_coverEM_disagreements"] = dis
print("disagreements MAJ vs coverEM:", len(dis)); [print("  ", d["item"], d["side"], "| ref:", d["reference"], "| ans:", d["answer"], "| cover", d["coverEM"], "maj", d["majority"]) for d in dis]
with open(HERE / "e1_llm_labels.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item"] + [f"{j}_{x}" for j in lab for x in ("X", "Y")])
    for it in items:
        x_is_after = key[it]["X_is"] == "after"
        w.writerow([it] + [lab[j][it]["after" if (x == "X") == x_is_after else "before"] if it in lab[j] else "" for j in lab for x in ("X", "Y")])

# ---------- (b) single format -> judge correctness for every run-B answer; (c) T1/T2 recomputed
S = {}
for j in ("J1", "J2"):
    S[j] = {}
    for r in jl(HERE / f"single_{j}.jsonl"):
        v = parse(r["answer"], ["correct"]); S[j][r["k"][2]] = v[0] if v else None
print("single unparsed", {j: sum(v is None for v in S[j].values()) for j in S})
def corr(kind, q, a):
    if kind == "cover": return metrics(a, pools[q]["golds"])["cover"]
    if kind == "em": return metrics(a, pools[q]["golds"])["em"]
    k = json.dumps([q, a], ensure_ascii=False)
    if kind in S: return float(S[kind][k] or 0)
    if kind == "J1&J2": return float(bool(S["J1"][k]) and bool(S["J2"][k]))
KINDS = ["cover", "em", "J1", "J2", "J1&J2"]
def tests(kind):
    R = len(READERS); D = {k: np.zeros((R, len(qs))) for k in ("HARM", "CONT", "RANDM")}
    for (reader, q), v in info.items():
        ri = READERS.index(reader); m = v["m"]; cb = corr(kind, q, cacheB[(reader, "B", q, tuple(range(m)))])
        for k in D:
            if v["R"][k]: D[k][ri, qi[q]] = np.mean([corr(kind, q, cacheB[(reader, "B", q, tuple(sel_del(m, i)))]) - cb for i in v["R"][k]])
    def pp(a):  # points over 450 questions, mean over readers in the rows
        a = np.asarray(a); return ratio_ci(a.sum(0), np.full(len(qs), a.shape[0]), bi)
    out = {}
    for name, rows in (("pooled", slice(None)), ("GPT-4o-mini", slice(0, 1)), ("GPT-4.1", slice(1, 2))):
        out[name] = {"HARM": pp(D["HARM"][rows]), "CONT": pp(D["CONT"][rows]), "RANDM": pp(D["RANDM"][rows]), "T1_HARM-CONT": pp((D["HARM"] - D["CONT"])[rows]), "T2_HARM-RANDM": pp((D["HARM"] - D["RANDM"])[rows])}
    adj = holm({k: out["pooled"][k]["p"] for k in ("T1_HARM-CONT", "T2_HARM-RANDM")})
    for k in adj: out["pooled"][k]["p_holm"] = adj[k]
    return out
OUT["T1_T2"] = {k: tests(k) for k in KINDS}
print("\nT1/T2 over 450 questions (pp), pooled two readers")
for k in KINDS:
    t = OUT["T1_T2"][k]; print(f" {k:6s} HARM {fmt(t['pooled']['HARM'])} | T1 {fmt(t['pooled']['T1_HARM-CONT'])} | T2 {fmt(t['pooled']['T2_HARM-RANDM'])}")
    for r in ("GPT-4o-mini", "GPT-4.1"): print(f"        {r}: T1 {fmt(t[r]['T1_HARM-CONT'])} | T2 {fmt(t[r]['T2_HARM-RANDM'])}")
# (d) pair vs single consistency for the 194 answers
cons = {}
for j in ("J1", "J2"):
    same = []
    for it in items:
        r = sheet[it]; q = key[it]["q"]
        for col, side in (("answer_X", "X"), ("answer_Y", "Y")):
            x_is_after = key[it]["X_is"] == "after"; s = "after" if (side == "X") == x_is_after else "before"
            same.append(lab[j][it][s] == S[j][json.dumps([q, r[col]], ensure_ascii=False)])
    cons[j] = float(np.mean(same))
OUT["pair_vs_single_agreement"] = cons; print("pair vs single", cons)

# ---------- E1b
E = load_cache(HERE.parent / "e1b_matched/e1b_answers.jsonl")
H = {k: v for k, v in info.items() if v["R"]["HARM"]}
def e1b(kind, run):
    R = len(READERS); dH = np.full((R, len(qs)), np.nan); dC = np.full((R, len(qs)), np.nan); gold = np.zeros((R, len(qs)), bool)
    for (reader, q), v in H.items():
        if v["ctrl"] is None: continue
        ri = READERS.index(reader); m = v["m"]; i = v["R"]["HARM"][0]; j = v["ctrl"]
        if run == "B":
            full = cacheB[(reader, "B", q, tuple(range(m)))]; ah = cacheB[(reader, "B", q, tuple(sel_del(m, i)))]
            kb = (reader, "B", q, tuple(sel_del(m, j))); ac = cacheB[kb] if kb in cacheB else E[[reader, "B2", q, sel_del(m, j)]]
        else:
            full = E[[reader, "C", q, list(range(m))]]; ah = E[[reader, "C", q, sel_del(m, i)]]; ac = E[[reader, "C", q, sel_del(m, j)]]
        cb = corr(kind, q, full); dH[ri, qi[q]] = corr(kind, q, ah) - cb; dC[ri, qi[q]] = corr(kind, q, ac) - cb; gold[ri, qi[q]] = pools[q]["fragments"][i]["is_gold"]
    def est(mask):
        ok = ~np.isnan(dH) & mask; d = np.where(ok, dH - dC, 0.0); h = np.where(ok, dH, 0.0); c = np.where(ok, dC, 0.0)
        n = ok.sum(0)
        return {"n_pairs": int(ok.sum()), "HARM_per_pair": ratio_ci(h.sum(0), n, bi), "CTRL_per_pair": ratio_ci(c.sum(0), n, bi), "HARM-CTRL_per_pair": ratio_ci(d.sum(0), n, bi),
                "HARM-CTRL_over450": ratio_ci(d.sum(0), np.full(len(qs), max(1, int(mask.any(1).sum()))), bi),
                "harm_fixed": int((h > 0).sum()), "harm_broke": int((h < 0).sum()), "ctrl_fixed": int((c > 0).sum()), "ctrl_broke": int((c < 0).sum())}
    allm = np.ones_like(gold); r0 = np.zeros_like(gold); r0[0] = True; r1 = np.zeros_like(gold); r1[1] = True
    return {"pooled": est(allm), "GPT-4o-mini": est(r0), "GPT-4.1": est(r1), "harm_gold": est(gold), "harm_nongold": est(~gold & ~np.isnan(dH))}
OUT["E1b"] = {run: {k: e1b(k, run) for k in KINDS} for run in ("B", "C")}
for run in ("B", "C"):
    print(f"\nE1b run {run}: HARM - gold-matched control (pp per pair)")
    for k in KINDS:
        e = OUT["E1b"][run][k]
        print(f" {k:6s} pooled n={e['pooled']['n_pairs']} HARM {fmt(e['pooled']['HARM_per_pair'],1)} CTRL {fmt(e['pooled']['CTRL_per_pair'],1)} DIFF {fmt(e['pooled']['HARM-CTRL_per_pair'],1)} | fixed/broke harm {e['pooled']['harm_fixed']}/{e['pooled']['harm_broke']} ctrl {e['pooled']['ctrl_fixed']}/{e['pooled']['ctrl_broke']}")
        if k in ("cover", "J1&J2"):
            for g in ("GPT-4o-mini", "GPT-4.1", "harm_gold", "harm_nongold"): print(f"        {g} n={e[g]['n_pairs']}: DIFF {fmt(e[g]['HARM-CTRL_per_pair'],1)} ; over450 {fmt(e[g]['HARM-CTRL_over450'])} ; harm fixed {e[g]['harm_fixed']} ctrl fixed {e[g]['ctrl_fixed']}")
    print("   over 450 q pooled (cover):", fmt(OUT["E1b"][run]["cover"]["pooled"]["HARM-CTRL_over450"]), " (J1&J2):", fmt(OUT["E1b"][run]["J1&J2"]["pooled"]["HARM-CTRL_over450"]))
# run C vs run B: recurrence over all 97 pairs
rec = {}
for kind in ("cover", "J1&J2"):
    c = {"n": 0, "C_full_wrong": 0, "C_fixed": 0, "C_broke": 0, "B_fixed": 0, "both_fixed": 0, "full_same_B_C": 0, "full_same_A_C": 0}
    for (reader, q), v in H.items():
        m = v["m"]; i = v["R"]["HARM"][0]
        fb = cacheB[(reader, "B", q, tuple(range(m)))]; hb = cacheB[(reader, "B", q, tuple(sel_del(m, i)))]
        fc = E[[reader, "C", q, list(range(m))]]; hc = E[[reader, "C", q, sel_del(m, i)]]
        dB = corr(kind, q, hb) - corr(kind, q, fb); dC_ = corr(kind, q, hc) - corr(kind, q, fc)
        c["n"] += 1; c["C_full_wrong"] += corr(kind, q, fc) == 0; c["C_fixed"] += dC_ > 0; c["C_broke"] += dC_ < 0; c["B_fixed"] += dB > 0; c["both_fixed"] += (dB > 0) and (dC_ > 0)
        c["full_same_B_C"] += normalize(fb) == normalize(fc); c["full_same_A_C"] += normalize(v["v"]["ans"]) == normalize(fc)
    rec[kind] = {k: int(x) for k, x in c.items()}
OUT["runC_recurrence_97"] = rec; print("\nrun C on the 97 pairs:", rec)
json.dump(OUT, open(HERE / "e1_results.json", "w"), indent=1, ensure_ascii=False)
