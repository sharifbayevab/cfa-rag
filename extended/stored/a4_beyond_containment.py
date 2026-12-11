"""Analysis 4 (stored outputs): (a) what the earlier own label adds beyond containment for supporting passages that are NOT answer-bearing,
evaluated on the fresh run; (b) what drives harm-label recurrence (full-answer drift between runs)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPRO = HERE.parents[2] / "experiments/repro"; sys.path.insert(0, str(REPRO))
from cfa_lib import jl, load_pools, load_signed, normalize
from e6_lib import READERS6, contains
pools = load_pools(); qs = sorted(pools); out = {}
S = {r: load_signed(r) for r in READERS6}
for name, (arun, path) in {"openai-gpt-4.1-mini": ("openai-gpt-4.1-mini", "inputs_e6/e7_loo_gpt.jsonl"), "gemini-gemini-3.5-flash-lite": ("gemini-gemini-3.5-flash-lite", "inputs_e6/e7_loo_gemini.jsonl"),
                           "hf-qwen3-4b": ("ollama-qwen3-4b-instruct", "inputs_e1/e1_loo.jsonl")}.items():
    F = {r["question_group"]: r for r in jl(REPRO / path)}; donors = [o for o in READERS6 if o not in (name, arun)]
    c = dict(sup=0, sup_nb=0, sup_nb_own=0, sup_nb_tr=0, nonsup_nb_gold=0, nonsup_nb_gold_own=0, nonsup_nb_gold_tr=0, sup_b=0, sup_b_own=0)
    h = dict(same_n=0, same_rec=0, diff_n=0, diff_rec=0, sameWrong_n=0, sameWrong_rec=0)
    for q in qs:
        f = F[q]; s = S[arun][q]; fr = pools[q]["fragments"]; m = len(fr)
        cfB = f["full_metrics"]["cover"]; dcB = np.array([x["cover"] for x in f["delete_metrics"]]); supB = dcB < cfB
        bear = contains(f["full_answer"], fr) > 0.5; gold = np.array([x["is_gold"] for x in fr], bool)
        cfA = s["full"]["cover"]; dcA = np.array([x["delete"]["cover"] for x in s["fragments"]]); own = np.array([x["del_flip"] > 0 for x in s["fragments"]])
        tr = np.mean([[x["del_flip"] > 0 for x in S[o][q]["fragments"]] for o in donors], 0) >= 0.4   # two or more of five donors (2 of 4 for Qwen)
        c["sup"] += supB.sum(); nb = supB & ~bear; c["sup_nb"] += nb.sum(); c["sup_nb_own"] += (nb & own).sum(); c["sup_nb_tr"] += (nb & tr).sum()
        b = supB & bear; c["sup_b"] += b.sum(); c["sup_b_own"] += (b & own).sum()
        if cfB == 1:
            neg = gold & ~supB & ~bear; c["nonsup_nb_gold"] += neg.sum(); c["nonsup_nb_gold_own"] += (neg & own).sum(); c["nonsup_nb_gold_tr"] += (neg & tr).sum()
        harmA = dcA > cfA; harmB = dcB > cfB; same = normalize(f["full_answer"]) == normalize(s["full"]["answer"])
        k = "same" if same else "diff"; h[k + "_n"] += harmA.sum(); h[k + "_rec"] += (harmA & harmB).sum()
    r = {"fresh_supporting_passages": int(c["sup"]), "not_answer_bearing": f"{c['sup_nb']} ({c['sup_nb']/c['sup']:.1%})",
         "not-bearing supporting flagged by own earlier label (recall)": f"{c['sup_nb_own']}/{c['sup_nb']} = {c['sup_nb_own']/c['sup_nb']:.3f}",
         "not-bearing supporting flagged by >=2 donors": f"{c['sup_nb_tr']}/{c['sup_nb']} = {c['sup_nb_tr']/c['sup_nb']:.3f}",
         "gold non-supporting non-bearing flagged by own (false alarm, correct questions)": f"{c['nonsup_nb_gold_own']}/{c['nonsup_nb_gold']} = {c['nonsup_nb_gold_own']/max(c['nonsup_nb_gold'],1):.3f}",
         "same, by >=2 donors": f"{c['nonsup_nb_gold_tr']}/{c['nonsup_nb_gold']} = {c['nonsup_nb_gold_tr']/max(c['nonsup_nb_gold'],1):.3f}",
         "bearing supporting flagged by own": f"{c['sup_b_own']}/{c['sup_b']} = {c['sup_b_own']/c['sup_b']:.3f}",
         "harm recurrence | full answer same in A and B": f"{h['same_rec']}/{h['same_n']} = {h['same_rec']/max(h['same_n'],1):.3f}",
         "harm recurrence | full answer differs": f"{h['diff_rec']}/{h['diff_n']} = {h['diff_rec']/max(h['diff_n'],1):.3f}"}
    out[name] = r; print(name, json.dumps(r, indent=1))
json.dump(out, open(HERE / "a4_beyond_containment.json", "w"), indent=1)
