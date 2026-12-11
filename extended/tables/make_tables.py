"""Build the LaTeX table rows from the stored result files.

Read-only: no model calls, no credentials. Every number is read from a JSON result file of
this folder (experiments) or from the stored-data analyses in stored/ and tables/.
Numbers of the originally submitted tables are not touched (they stay in the tab_r2_*.tex files).

  python3 tables/make_tables.py

Writes manuscript/tab_rs_*.tex and prints every file it wrote.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = HERE.parent
MAN = W.parents[1] / "manuscript"
J = lambda p: json.load(open(W / p))

E1 = J("e1_judges/e1_results.json")
E2 = J("e2_retrieval/e2_results.json")
E3A = J("e3_reasoning/e3a_results.json")
E3B = J("e3_reasoning/e3a2_results.json")
CC = J("e3_reasoning/cc_results.json")
E4 = J("e4_compress/e4_results.json")
E4A = J("e4_compress/e4_audit.json")
S1 = J("s_extra/s1_results.json")
S2 = J("s_extra/s2_results.json")
A1 = J("stored/a1_harm_audit.json")
A3 = J("stored/a3_specificity.json")
G31 = json.load(open(HERE / "gemini31_sensitivity.json"))


def val(e):
    for k in ("est", "mean", "diff", "share"):
        if k in e:
            return e[k]
    raise KeyError(e)


def num(x, d=1, sign=False):
    s = f"{abs(x):.{d}f}"
    if float(s) == 0:
        return s
    if x < 0:
        return "$-$" + s
    return ("+" if sign else "") + s


def ci(e, d=1, sign=True, star=False):
    lo, hi = e["ci95"]
    return f"{num(val(e), d, sign)} [{num(lo, d)}, {num(hi, d)}]" + ("$^{*}$" if star else "")


def auc(e):
    return ci(e, 3, sign=False)


def write(name, rows):
    p = MAN / f"{name}.tex"
    p.write_text("\n".join(rows) + "\n")
    print("wrote", p.relative_to(MAN.parent), len(rows), "rows")


def sig(e):
    return e.get("p_holm", 1.0) < 0.05


# ---------------------------------------------------------------- Table: signals (reasoning readers, utility, own probes)
def parse(s):  # "+0.938 [+0.912, +0.963] p=0.0005" -> dict
    a = s.replace("[", " ").replace("]", " ").replace(",", " ").split()
    return {"mean": float(a[0]), "ci95": [float(a[1]), float(a[2])]}


rows = []
rows.append(r"\multicolumn{3}{l}{\textit{Reasoning readers, 150 questions}} \\")
rows.append(r" & GPT-5-mini & Gemini-2.5-flash \\")
rows.append(rf"Eligible questions $n$ & {E3A['within_gold_auc_supporting']['transfer']['n']} & {E3B['within_gold_auc_supporting']['transfer']['n']} \\")
for lab, k in (("Transferred CFA", "transfer"), ("Own-answer containment", "anscont"), ("bge", "bge")):
    rows.append(f"{lab} & {auc(E3A['within_gold_auc_supporting'][k])} & {auc(E3B['within_gold_auc_supporting'][k])} \\\\")
rows.append(r"\midrule")
g, m = "gpt-4.1-mini-2025-04-14", "gemini-3.5-flash-lite"
rows.append(r"\multicolumn{3}{l}{\textit{Fresh probes, 450 questions}} \\")
rows.append(r" & GPT-4.1-mini & Gemini-3.5-fl. \\")
rows.append(rf"Eligible questions $n$ & {S2[g]['within_gold_auc']['utility']['n']} & {S2[m]['within_gold_auc']['utility']['n']} \\")
for lab, k in (("LLM utility judgment", "utility"), ("Transferred CFA", "transfer"), ("Own-answer containment", "anscont"), ("bge", "bge")):
    rows.append(f"{lab} & {auc(S2[g]['within_gold_auc'][k])} & {auc(S2[m]['within_gold_auc'][k])} \\\\")
rows.append(r"\addlinespace[2pt]")
ag, am = A3["openai-gpt-4.1-mini"], A3["gemini-gemini-3.5-flash-lite"]
import statistics
for lab, k in (("Own earlier probes", "own_earlier_label"), ("Five other readers", "consensus_5"), ("Own probes + five others", "own+consensus")):
    rows.append(f"{lab} & {auc(parse(ag[k]))} & {auc(parse(am[k]))} \\\\")
A2 = J("stored/a2_labels.json")["own_vs_consensus"]
rows.append(f"One other reader & {auc(parse(A2['openai-gpt-4.1-mini']['one_donor_mean']))} & {auc(parse(A2['gemini-gemini-3.5-flash-lite']['one_donor_mean']))} \\\\")
rows.append(f"Own $-$ one other reader & {ci(parse(ag['own - mean single donor']), 3)} & {ci(parse(am['own - mean single donor']), 3)} \\\\")
write("tab_rs_signals", rows)

# ---------------------------------------------------------------- Harm table: sensitivity rows for Gemini-3.1-flash-lite
def harmrow(lab, b):
    return (f"{lab} & {ci(b['HARM'])} & {ci(b['CONT'])} & {ci(b['RANDM'])} & {ci(b['T1_HARM-CONT'])} & {ci(b['T2_HARM-RANDM'])} \\\\")


rows = [harmrow("Gemini-3.1-flash-lite (300 questions)", G31["gemini31_only"]),
        harmrow("All three readers", G31["three_readers"])]
write("tab_rs_harm_sens", rows)

# ---------------------------------------------------------------- Table: validation of the audit on the 97 pairs
P, T = E1["pairs"], E1["T1_T2"]
rows = []
for lab, pk, tk in (("Cover-EM", "coverEM", "cover"), ("Strict EM", "strictEM", "em"),
                    ("Judge 1 (GPT-4.1)", "J1", "J1"), ("Judge 2 (Gemini-3.5-flash)", "J2", "J2"),
                    ("Judge 3 (DeepSeek-v4-pro)", "J3", None), ("Majority of three judges", "MAJ", None),
                    ("Judges 1 and 2 both", None, "J1&J2")):
    c = [lab]
    if pk:
        c += [str(P[pk]["corrections"]), str(P[pk]["regressions"]), str(P[pk]["before_correct"])]
    else:
        c += ["--", "--", "--"]
    if tk:
        t = T[tk]["pooled"]
        c += [ci(t["HARM"]), ci(t["T1_HARM-CONT"], star=sig(t["T1_HARM-CONT"])), ci(t["T2_HARM-RANDM"], star=sig(t["T2_HARM-RANDM"]))]
    else:
        c += ["--", "--", "--"]
    rows.append(" & ".join(c) + r" \\")
write("tab_rs_harmvalid_a", rows)

rows = []
for run, runlab in (("B", "Run B"), ("C", "Run C")):
    for mk, mlab in (("cover", "cover-EM"), ("em", "strict EM"), ("J1&J2", "judges 1 and 2")):
        b = E1["E1b"][run][mk]["pooled"]
        rows.append(f"{runlab}, {mlab} & {ci(b['HARM_per_pair'])} & {ci(b['CTRL_per_pair'])} & {ci(b['HARM-CTRL_per_pair'])} & "
                    f"{b['harm_fixed']} / {b['harm_broke']} & {b['ctrl_fixed']} / {b['ctrl_broke']} \\\\")
    if run == "B":
        rows.append(r"\addlinespace[2pt]")
write("tab_rs_harmvalid_b", rows)

# ---------------------------------------------------------------- Table: retrieved pools
NICE = {"gpt-4o-mini-2024-07-18": "GPT-4o-mini", "gpt-4.1-mini-2025-04-14": "GPT-4.1-mini", "gemini-3.5-flash-lite": "Gemini-3.5-flash-lite"}
rows = []
frac = lambda s: (int(s.split("/")[0]), int(s.split("/")[1]))
for r, lab in NICE.items():
    x = E2["readers"][r]; a = x["audit"]["cover"]
    rows.append(f"{lab} & {val(x['full_all']['cover']):.1f} & {x['questions_with_harmful']} & {100 * x['A_vs_B_full']['answer_same_normalized']:.1f} & "
                f"{ci(a['HARM'])} & {ci(a['CONT'])} & {ci(a['T1_HARM-CONT'])} & {ci(a['T2_HARM-RANDM'])} & {a['HARM_fixed']} / {a['HARM_broke']} \\\\")
rows.append(r"\midrule")
for mk, lab in (("cover", "Three readers, cover-EM"), ("em", "Three readers, strict EM"), ("J2&J3", "Three readers, judges 2 and 3")):
    a = E2["audit_pooled"][mk]
    rows.append(f"{lab} & -- & {a['n_fire']['HARM']} & -- & {ci(a['HARM'])} & {ci(a['CONT'])} & {ci(a['T1_HARM-CONT'], star=sig(a['T1_HARM-CONT']))} & "
                f"{ci(a['T2_HARM-RANDM'], star=sig(a['T2_HARM-RANDM']))} & {a['HARM_fixed']} / {a['HARM_broke']} \\\\")
write("tab_rs_retrieval", rows)

# appendix: retrieval statistics, roles and ranking on retrieved pools
rows = []
for dk, lab in (("hotpotqa", "HotpotQA"), ("2wiki", "2Wiki"), ("musique", "MuSiQue"), ("all", "All 450")):
    x = E2["retrieval"][dk]
    rows.append(f"{lab} & {x['title_recall_bm25@10']:.3f} & {x['title_recall_bm25@100']:.3f} & {x['title_recall_pool']:.3f} & "
                f"{100 * x['all_gold_titles_pool']:.1f} & {100 * x['any_gold_title_pool']:.1f} & {100 * x['answerable_pool']:.1f} \\\\")
write("tab_rs_e2_retrieval", rows)

rows = []
for r, lab in NICE.items():
    x = E2["readers"][r]; rc = x["role_counts"]
    s1, s2 = frac(x["supporting_without_reader_answer"]); h1, h2 = frac(x["harmful_without_wrong_answer"])
    rows.append(f"{lab} & {val(x['full_all']['cover']):.1f} & {x['full_answerable_slice']['cover']:.1f} & {x['full_unanswerable_slice']['cover']:.1f} & "
                f"{rc['supporting']} & {rc['harmful']} & {rc['brittle']} & {rc['inert']} & {s1}/{s2} ({100 * s1 / s2:.0f}\\%) & {h1}/{h2} ({100 * h1 / h2:.0f}\\%) & {x['selected_harm_recurs_in_B']} \\\\")
write("tab_rs_e2_roles", rows)

rows = []
for r, lab in NICE.items():
    x = E2["readers"][r]; p, e = x["auc_supporting_within_pool"], x["auc_supporting_within_evidence"]
    rows.append(f"{lab} & {p['transfer']['n']} & {p['transfer']['mean']:.3f} & {p['anscont']['mean']:.3f} & {p['bge']['mean']:.3f} & "
                f"{e['transfer']['n']} & {e['transfer']['mean']:.3f} & {e['anscont']['mean']:.3f} & {e['bge']['mean']:.3f} \\\\")
write("tab_rs_e2_rank", rows)

rows = []
for r, lab in NICE.items():
    s = E2["readers"][r]["selection"]; mo, c = s["mean_over_budgets"], s["contrasts"]
    rows.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{lab}}}, full pool {val(E2['readers'][r]['full_all']['cover']):.1f}}} \\")
    rows.append(f"Mean cover-EM & {val(mo['bge']):.1f} & {val(mo['anscont']):.1f} & {val(mo['cfa_exact']):.1f} & {val(mo['cfa_transfer']):.1f} \\\\")
    for k, lab2 in (("cfa_transfer-bge", "Transferred CFA $-$ bge"), ("cfa_transfer-anscont", "Transferred CFA $-$ containment"),
                    ("cfa_exact-bge", "Exact CFA $-$ bge"), ("cfa_exact-anscont", "Exact CFA $-$ containment"), ("anscont-bge", "Containment $-$ bge"),
                    ("anscont-full", "Containment $-$ full pool"), ("cfa_transfer-full", "Transferred CFA $-$ full pool")):
        rows.append(rf"\quad {lab2} & \multicolumn{{4}}{{l}}{{{ci(c[k], star=sig(c[k]))}}} \\")
    if lab != "Gemini-3.5-flash-lite":
        rows.append(r"\midrule")
write("tab_rs_e2_sel", rows)

# ---------------------------------------------------------------- Table: compression at matched tokens
RD = ["gpt-4.1-mini-2025-04-14", "gemini-3.5-flash-lite", "Qwen3-4B-Instruct-2507 (HF, Spark)"]
rows = []
for k, lab in (("full", "Full context"), ("provence@0.1", "Provence"), ("cfa_transfer@0.1", "Transferred CFA"), ("anscont@0.1", "Own-answer containment"),
               ("cfa_exact@0.1", "Exact CFA"), ("bge@0.1", "bge"), ("llmlingua2@0.1", "LLMLingua-2")):
    a = E4[RD[0]]["arms"][k]
    rows.append(f"{lab} & {a['tokens_mean']:,.0f} & {a['passages_mean']:.1f} & " + " & ".join(f"{val(E4[r]['arms'][k]['cover']):.1f}" for r in RD) + r" \\")
rows.append(r"\addlinespace[2pt]")
for k, lab in (("provence-cfa_transfer", "Provence $-$ transferred CFA"), ("provence-anscont", "Provence $-$ containment"),
               ("llmlingua2-cfa_transfer", "LLMLingua-2 $-$ transferred CFA"), ("cfa_transfer-bge", "Transferred CFA $-$ bge"),
               ("cfa_transfer-anscont", "Transferred CFA $-$ containment"), ("provence-full", "Provence $-$ full context")):
    rows.append(f"{lab} & & & " + " & ".join(ci(E4[r]["contrasts"]["0.1"][k], star=sig(E4[r]["contrasts"]["0.1"][k])) for r in RD) + r" \\")
write("tab_rs_compress", rows)

rows = []
A = E4A["0.1"]["readers"]
for k, lab in (("GPT-4.1-mini (fresh LOO)", "GPT-4.1-mini"), ("Gemini-3.5-flash-lite (fresh LOO)", "Gemini-3.5-flash-lite"), ("Qwen3-4B HF (fresh LOO)", "Qwen3-4B (HF)")):
    x = A[k]
    rows.append(f"{lab} & {x['supporting']['provence_kept']['share']:.2f} ({x['supporting']['provence_kept']['n']}) & {x['harmful']['provence_kept']['share']:.2f} ({x['harmful']['provence_kept']['n']}) & "
                f"{x['brittle']['provence_kept']['share']:.2f} & {x['inert']['provence_kept']['share']:.2f} & {x['supporting']['bge_topk_kept']['share']:.2f} & {x['harmful']['bge_topk_kept']['share']:.2f} \\\\")
write("tab_rs_compress_roles", rows)

# ---------------------------------------------------------------- appendix: reasoning readers
rows = []
for E, lab in ((E3A, "GPT-5-mini"), (E3B, "Gemini-2.5-flash")):
    rc = E["role_counts"]; s1, s2 = frac(E["supporting_without_reader_answer"]); h1, h2 = frac(E["harmful_without_wrong_answer"])
    rows.append(f"{lab} & {ci(E['full_accuracy_A']['cover'], sign=False)} & {rc['supporting']} & {rc['harmful']} & {rc['brittle']} & {rc['inert']} & "
                f"{E['questions_with_harmful']} & {s1}/{s2} & {h1}/{h2} & {100 * E['A_vs_B_full']['answer_same_normalized']:.1f} & {E['selected_harm_recurs_in_B']} \\\\")
write("tab_rs_reason_roles", rows)

rows = []
for E, lab, keys in ((E3A, "GPT-5-mini", ("cover", "em", "J1&J2", "J2&J3")), (E3B, "Gemini-2.5-flash", ("cover", "em", "J2&J3"))):
    for mk in keys:
        a = E["audit"][mk]
        ml = {"cover": "cover-EM", "em": "strict EM", "J1&J2": "judges 1 and 2", "J2&J3": "judges 2 and 3"}[mk]
        rows.append(f"{lab}, {ml} & {ci(a['HARM'])} & {ci(a['CONT'])} & {ci(a['T1_HARM-CONT'], star=sig(a['T1_HARM-CONT']))} & "
                    f"{ci(a['T2_HARM-RANDM'], star=sig(a['T2_HARM-RANDM']))} & {a['HARM_fixed']} / {a['HARM_broke']} & {a['CONT_fixed']} / {a['CONT_broke']} \\\\")
    if lab == "GPT-5-mini":
        rows.append(r"\addlinespace[2pt]")
write("tab_rs_reason_audit", rows)

# ---------------------------------------------------------------- appendix: ContextCite on two further open readers
rows = []
for k, lab in (("cc_phi4mini", "Phi-4-mini"), ("cc_granite33_2b", "granite-3.3-2b")):
    x = CC[k]; mo, c = x["arms_mean_over_budgets"], x["contrasts"]
    rows.append(f"{lab} & {val(x['full']['cover']):.1f} & {val(mo['bge']['cover']):.1f} & {val(mo['cfa_exact']['cover']):.1f} & {val(mo['contextcite32']['cover']):.1f} & "
                f"{ci(c['cfa_exact-contextcite32'])} & {ci(c['cfa_exact-bge'])} & {auc(x['auc_cc_for_loo_change'])} \\\\")
write("tab_rs_cc", rows)

# ---------------------------------------------------------------- macros for numbers quoted in the text
mac = {}
def M(name, v):
    mac[name] = v
t = T["J1&J2"]["pooled"]
M("rsJudgeHarm", ci(t["HARM"], sign=False)); M("rsJudgeTone", ci(t["T1_HARM-CONT"], sign=False)); M("rsJudgeTtwo", ci(t["T2_HARM-RANDM"], sign=False))
b = E1["E1b"]["B"]["cover"]["pooled"]
M("rsCtrlDiff", ci(b["HARM-CTRL_per_pair"], sign=False)); M("rsCtrlDiffC", ci(E1["E1b"]["C"]["cover"]["pooled"]["HARM-CTRL_per_pair"], sign=False))
M("rsCtrlOver", ci(b["HARM-CTRL_over450"], sign=False))
a = E2["audit_pooled"]["cover"]
M("rsRetHarm", ci(a["HARM"], sign=False)); M("rsRetTone", ci(a["T1_HARM-CONT"], sign=False)); M("rsRetTtwo", ci(a["T2_HARM-RANDM"], sign=False))
(HERE / "rs_macros_check.json").write_text(json.dumps(mac, indent=1))
print(json.dumps(mac, indent=1))
print("S1", S1["counts"])
print("kappa", {k: v for k, v in E1["kappa_194_answers"].items()})
print("runC", E1["runC_recurrence_97"])
print("E1b B by gold", {k: (E1["E1b"]["B"]["cover"][k]["n_pairs"], E1["E1b"]["B"]["cover"][k]["harm_fixed"], E1["E1b"]["B"]["cover"][k]["ctrl_fixed"], ci(E1["E1b"]["B"]["cover"][k]["HARM-CTRL_per_pair"])) for k in ("harm_gold", "harm_nongold")})
print("E1b over450", {r: ci(E1["E1b"]["B"]["cover"][r]["HARM-CTRL_over450"]) for r in ("pooled", "GPT-4o-mini", "GPT-4.1")}, "judges", ci(E1["E1b"]["B"]["J1&J2"]["pooled"]["HARM-CTRL_over450"]), "C", ci(E1["E1b"]["C"]["cover"]["pooled"]["HARM-CTRL_over450"]))
print("E4 EM provence-transfer", {r: ci(E4[r]["contrasts"]["0.1"]["provence-cfa_transfer (EM)"]) for r in RD})
print("E4 0.5", {r: (ci(E4[r]["contrasts"]["0.5"]["provence-cfa_transfer"]), ci(E4[r]["contrasts"]["0.5"]["llmlingua2-cfa_transfer"])) for r in RD})
print("gold kept", E4A["0.1"]["gold_kept_provence"]["share"], E4A["0.1"]["gold_kept_bge_topk"]["share"])
print("S2", {r: (ci(S2[r]["transfer-utility"], 3), S2[r]["mean_selected"]) for r in S2})
print("E2 n_fire", E2["audit_pooled"]["cover"]["n_fire"], {r: E2["readers"][r]["audit"]["cover"]["n_fire"] for r in NICE})
print("E2 gem judges", {k: ci(E2["readers"]["gemini-3.5-flash-lite"]["audit"]["J2&J3"][k]) for k in ("HARM", "CONT", "T1_HARM-CONT", "T2_HARM-RANDM")})
print("E3 auc diff", {n: {k: ci(v, 3) for k, v in E["within_gold_auc_diff"].items()} for n, E in (("gpt5mini", E3A), ("gem25", E3B))})
print("E3 pool auc", {n: {k: round(v["mean"], 3) for k, v in E["within_pool_auc_supporting"].items()} for n, E in (("gpt5mini", E3A), ("gem25", E3B))})

# ---------------------------------------------------------------- Table: key results (new numbers from JSON; numbers of the
# submitted version are constants copied from tab_r2_withingold.tex, tab_r2_family.tex, tab_r2_selection.tex, tab_r2_cost.tex,
# tab_r2_nonbearing.tex and the harm table of the submitted manuscript)
wg = lambda E, k: f"{E['within_gold_auc_supporting'][k]['mean']:.2f}"
s2 = lambda r, k: f"{S2[r]['within_gold_auc'][k]['mean']:.2f}"
pr = [A[k] for k in ("GPT-4.1-mini (fresh LOO)", "Gemini-3.5-flash-lite (fresh LOO)", "Qwen3-4B HF (fresh LOO)")]
kr = lambda role: f"{min(x[role]['provence_kept']['share'] for x in pr):.2f}--{max(x[role]['provence_kept']['share'] for x in pr):.2f}"
pc = [val(E4[r]['contrasts']['0.1']['provence-cfa_transfer']) for r in RD]
ret = E2["audit_pooled"]["cover"]; tj = T["J1&J2"]["pooled"]; tc = T["cover"]["pooled"]
rows = [
 r"\multicolumn{3}{l}{\textit{Reliance and relevance (Section~\ref{sec:res-gold})}} \\",
 r"Supporting passage among gold passages & Seven readers, 99--178 eligible questions of 450 & AUC 0.79--0.90 for transferred CFA, 0.74--0.85 with other-family donors, 0.74--0.89 for own-answer containment, 0.30--0.54 for bge \\",
 rf"Same test, reasoning readers & GPT-5-mini and Gemini-2.5-flash, {E3A['within_gold_auc_supporting']['transfer']['n']} and {E3B['within_gold_auc_supporting']['transfer']['n']} eligible questions of 150 & AUC {wg(E3A,'transfer')} and {wg(E3B,'transfer')} for transferred CFA, {wg(E3A,'anscont')} and {wg(E3B,'anscont')} for containment, {wg(E3A,'bge')} and {wg(E3B,'bge')} for bge \\",
 rf"Reader-specific component & GPT-4.1-mini and Gemini-3.5-flash-lite, fresh probes & AUC {parse(ag['own_earlier_label'])['mean']:.2f} and {parse(am['own_earlier_label'])['mean']:.2f} for the reader's own earlier probes, {parse(A2['openai-gpt-4.1-mini']['one_donor_mean'])['mean']:.2f} and {parse(A2['gemini-gemini-3.5-flash-lite']['one_donor_mean'])['mean']:.2f} for one other reader \\",
 rf"LLM utility judgment & Same two readers & AUC {s2(g,'utility')} and {s2(m,'utility')} \\",
 r"\midrule",
 r"\multicolumn{3}{l}{\textit{Harmful passages (Section~\ref{sec:res-harm})}} \\",
 rf"Harm deletion in an independent run & GPT-4o-mini and GPT-4.1, 97 reader--question pairs & {ci(tc['HARM'])} points, {ci(tc['T1_HARM-CONT'])} above wrong-answer containment, {ci(tc['T2_HARM-RANDM'])} above a random distractor \\",
 rf"Same test with LLM judges & Three judges, blind to the order of the answers & {P['MAJ']['corrections']} of {P['coverEM']['corrections']} corrections confirmed, {ci(tj['HARM'])} points, {ci(tj['T1_HARM-CONT'])} and {ci(tj['T2_HARM-RANDM'])} above the two controls \\",
 rf"Control matched on gold status & {E1['E1b']['B']['cover']['pooled']['n_pairs']} pairs, second and third run & {ci(E1['E1b']['B']['cover']['pooled']['HARM-CTRL_per_pair'])} and {ci(E1['E1b']['C']['cover']['pooled']['HARM-CTRL_per_pair'])} points per pair above the control \\",
 rf"Retrieved pools & BM25 and bge over 21 million Wikipedia passages, three readers, {ret['n_fire']['HARM']} pairs & {ci(ret['HARM'])} points, {ci(ret['T1_HARM-CONT'])} above containment, {ci(ret['T2_HARM-RANDM'])} above a random distractor \\",
 r"\midrule",
 r"\multicolumn{3}{l}{\textit{Signed roles and cheaper signals (Section~\ref{sec:res-roles})}} \\",
 r"Harmful passages that contain the wrong answer & Six readers, 1,168 harmful passages & 13.2\% \\",
 r"Supporting passages that are not answer-bearing & Seven readers & 40--64\% \\",
 rf"Passages kept by Provence, by CFA role & Three readers & Supporting {kr('supporting')}, harmful {kr('harmful')}, inert {kr('inert')} \\",
 r"\midrule",
 r"\multicolumn{3}{l}{\textit{Context selection as an application (Section~\ref{sec:res-budget})}} \\",
 r"Budget-averaged cover-EM, datasets' pools & Three readers, six budgets & Transferred CFA exceeds bge by 3.3--6.1 points and differs from one-call own-answer containment by $-$0.6 to +1.0 \\",
 rf"Matched tokens, about 160 & Three readers & Provence exceeds transferred CFA by {min(pc):.1f}--{max(pc):.1f} points \\",
 r"Model calls per question & & 1 for own-answer containment, 14.3 for exact CFA, 57--72 donor calls for transferred CFA \\",
]
write("tab_rs_summary", rows)
