"""Read-only audit of frozen caches of the extended experiments; no model calls or credentials."""
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPRO = ROOT / "experiments/repro"
sys.path.insert(0, str(REPRO))
from cfa_lib import load_pools, load_signed, metrics, normalize  # noqa: E402
from e6_lib import contains  # noqa: E402


def sel_del(m, i):
    return tuple(j for j in range(m) if j != i)


def rules(reader, q, v, p, b):
    """Same decision rules as c1_confirm.py, copied to avoid its tokenizer import."""
    fr = p["fragments"]
    m = len(fr)
    harm = v["dc"] > v["cf"]
    wrong = v["cf"] == 0
    gold = np.array([f["is_gold"] for f in fr], bool)
    out = {"HARM": [], "CONT": [], "RANDM": [], "RANDA": []}
    rng = np.random.default_rng(int(hashlib.sha256(f"c1confirm|{reader}|{q}".encode()).hexdigest()[:16], 16))
    if harm.any():
        c = np.where(harm)[0]
        out["HARM"] = [int(c[np.argmin(b[c])])]
        cand = sorted(int(i) for i in range(m) if not gold[i] and not harm[i]) or sorted(int(i) for i in range(m) if not harm[i])
        out["RANDM"] = [int(x) for x in rng.permutation(cand)[:3]]
    cont = contains(v["ans"], fr) * wrong
    if cont.max() > 0.5:
        c = np.where(cont > 0.5)[0]
        out["CONT"] = [int(c[np.argmin(b[c])])]
    if wrong:
        out["RANDA"] = [int(rng.integers(m))]
    return out


def jl(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def main():
    pools = load_pools()
    bge = json.loads((REPRO / "outputs/e3_bge_reranker_scores.json").read_text())["scores"]
    cache = {(x["reader"], x["run"], x["q"], tuple(x["sel"])): x["answer"]
             for x in jl(REPRO / "outputs/c1_confirm_answers.jsonl")}
    report = {}

    # GPT-4.1 run B was generated only for questions where at least one rule fires.
    for reader in ("openai-gpt-4.1", "openai-gpt-4o-mini"):
        S = load_signed(reader)
        n = collections.Counter()
        shared = collections.Counter()
        selected_gold = collections.Counter()
        matched = collections.Counter()
        for q, s in S.items():
            p = pools[q]
            v = {"cf": s["full"]["cover"],
                 "dc": [f["delete"]["cover"] for f in s["fragments"]],
                 "ans": s["full"]["answer"]}
            v["dc"] = np.array(v["dc"])
            R = rules(reader, q, v, p, np.array(bge[q], float))
            if not (R["HARM"] or R["CONT"]):
                continue
            m = len(p["fragments"])
            fk = (reader, "B", q, tuple(range(m)))
            if fk not in cache:
                continue
            n["firing"] += 1
            full_b = cache[fk]
            n["full_same"] += normalize(full_b) == normalize(v["ans"])
            n["full_cover_same"] += metrics(full_b, p["golds"])["cover"] == v["cf"]
            for rule in ("HARM", "CONT"):
                if R[rule]:
                    n[rule] += 1
                    i = R[rule][0]
                    selected_gold[rule + "_gold"] += bool(p["fragments"][i]["is_gold"])
                    selected_gold[rule + "_nongold"] += not bool(p["fragments"][i]["is_gold"])
                    if rule == "HARM":
                        a_del = s["fragments"][i]["delete"]["answer"]
                        bk = (reader, "B", q, sel_del(m, i))
                        if bk in cache:
                            n["harm_delete_same"] += normalize(cache[bk]) == normalize(a_del)
                            n["harm_recur"] += metrics(cache[bk], p["golds"])["cover"] > metrics(full_b, p["golds"])["cover"]
                        status = bool(p["fragments"][i]["is_gold"])
                        candidates = [j for j in range(m) if j != i and bool(p["fragments"][j]["is_gold"]) == status and not (v["dc"][j] > v["cf"])]
                        matched["eligible_pairs"] += bool(candidates)
                        matched["no_control_same_status"] += not bool(candidates)
                        if candidates:
                            j = candidates[int(hashlib.sha256(f"matched|{reader}|{q}".encode()).hexdigest()[:8], 16) % len(candidates)]
                            matched["one_draw_cached"] += (reader, "B", q, sel_del(m, j)) in cache
            if R["HARM"] and R["CONT"]:
                shared["n"] += 1
                shared["same_passage"] += R["HARM"][0] == R["CONT"][0]
                cb = metrics(full_b, p["golds"])["cover"]
                for rule in ("HARM", "CONT"):
                    a = cache[(reader, "B", q, sel_del(m, R[rule][0]))]
                    d = metrics(a, p["golds"])["cover"] - cb
                    shared[rule + "_correct"] += d > 0
                    shared[rule + "_regress"] += d < 0
                    shared[rule + "_delta"] += d
        report[reader] = {"counts": dict(n), "selected_gold": dict(selected_gold), "shared": dict(shared), "gold_matched_random_feasibility": dict(matched)}

    # Gemini-3.1 full and post-deletion agreement between A and B.
    reader = "gemini-gemini-3.1-flash-lite"
    N = collections.Counter()
    by_rule = collections.Counter()
    for (r, run, q, sel), ans_a in cache.items():
        if r != reader or run != "A":
            continue
        k = (r, "B", q, sel)
        if k not in cache:
            continue
        m = len(pools[q]["fragments"])
        kind = "full" if len(sel) == m else "deletion"
        N[kind + "_pairs"] += 1
        N[kind + "_same"] += normalize(ans_a) == normalize(cache[k])
        N[kind + "_cover_same"] += metrics(ans_a, pools[q]["golds"])["cover"] == metrics(cache[k], pools[q]["golds"])["cover"]
    report[reader] = dict(N)

    # Semantic judge sample stratified by role of the underlying deletion.
    loo = {x["question_group"]: x for x in jl(REPRO / "inputs_e1/e1_loo.jsonl")}
    J = collections.defaultdict(collections.Counter)
    for x in json.loads((REPRO / "outputs/e5_equivalence_judge.json").read_text())["pairs"]:
        q, i = x["pair_id"].rsplit("|", 1)
        row = loo[q]
        full = row["full_metrics"]["cover"]
        after = row["delete_metrics"][int(i)]["cover"]
        changed = bool(x["changed_by_rule"])
        role = "supporting" if after < full else "harmful" if after > full else "brittle" if changed else "inert"
        c = J[role]
        c["sampled"] += 1
        c["changed"] += changed
        c["equivalent_changed"] += changed and x["judge_different"] == 0
        c["different_changed"] += changed and x["judge_different"] == 1
    report["semantic_by_role"] = {k: dict(v) for k, v in J.items()}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
