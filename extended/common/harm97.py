"""The 97 confirmatory harmful-deletion pairs and the paper's rules, rebuilt from stored data (read-only)."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rlib import REPRO, jl
from cfa_lib import load_pools, load_signed, metrics, normalize, boot_indices
from e6_lib import contains

READERS = ["openai-gpt-4o-mini", "openai-gpt-4.1"]
SNAP = {"openai-gpt-4o-mini": "gpt-4o-mini-2024-07-18", "openai-gpt-4.1": "gpt-4.1-2025-04-14"}
K = 3


def rules(reader, q, v, p, b, tag="c1confirm"):
    """Verbatim logic of c1_confirm.rules (copied to avoid importing its API clients)."""
    fr = p["fragments"]; m = len(fr); harm = v["dc"] > v["cf"]; wrong = v["cf"] == 0
    gold = np.array([f["is_gold"] for f in fr], bool)
    out = {"HARM": [], "CONT": [], "RANDM": [], "RANDA": []}
    rng = np.random.default_rng(int(hashlib.sha256(f"{tag}|{reader}|{q}".encode()).hexdigest()[:16], 16))
    if harm.any():
        c = np.where(harm)[0]; out["HARM"] = [int(c[np.argmin(b[c])])]
        cand = sorted(int(i) for i in range(m) if not gold[i] and not harm[i]) or sorted(int(i) for i in range(m) if not harm[i])
        out["RANDM"] = [int(x) for x in rng.permutation(cand)[:K]]
    cont = contains(v["ans"], fr) * wrong
    if cont.max() > 0.5:
        c = np.where(cont > 0.5)[0]; out["CONT"] = [int(c[np.argmin(b[c])])]
    if wrong: out["RANDA"] = [int(rng.integers(m))]
    return out


def matched_control(reader, q, v, p, i):
    m = len(p["fragments"]); status = bool(p["fragments"][i]["is_gold"])
    cand = [j for j in range(m) if j != i and bool(p["fragments"][j]["is_gold"]) == status and not (v["dc"][j] > v["cf"])]
    if not cand: return None
    return cand[int(hashlib.sha256(f"matched|{reader}|{q}".encode()).hexdigest()[:8], 16) % len(cand)]


def load():
    pools = load_pools(); qs = sorted(pools)
    bge = json.load(open(REPRO / "outputs/e3_bge_reranker_scores.json"))["scores"]
    cacheB = {(r["reader"], r["run"], r["q"], tuple(r["sel"])): r["answer"] for r in jl(REPRO / "outputs/c1_confirm_answers.jsonl")}
    info = {}
    for reader in READERS:
        S = load_signed(reader)
        for q in qs:
            s = S[q]; p = pools[q]; m = len(p["fragments"])
            v = {"cf": s["full"]["cover"], "dc": np.array([f["delete"]["cover"] for f in s["fragments"]]), "ans": s["full"]["answer"]}
            R = rules(reader, q, v, p, np.array(bge[q], float))
            if not (R["HARM"] or R["CONT"]) or (reader, "B", q, tuple(range(m))) not in cacheB: continue
            info[(reader, q)] = {"R": R, "v": v, "m": m, "ctrl": matched_control(reader, q, v, p, R["HARM"][0]) if R["HARM"] else None}
    return pools, qs, bge, cacheB, info


def ratio_ci(num, den, bi, scale=100.0):
    """Ratio estimator sum(num)/sum(den) over questions with question bootstrap. num, den: arrays over questions."""
    num = np.asarray(num, float); den = np.asarray(den, float)
    boots = num[bi].sum(1) / np.maximum(den[bi].sum(1), 1e-9) * scale
    p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    return {"est": float(num.sum() / max(den.sum(), 1e-9) * scale), "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])], "p": float(min(1.0, max(p, 1 / len(bi)))), "n": float(den.sum())}


def fmt(e, d=2): return f"{e['est']:+.{d}f} [{e['ci95'][0]:+.{d}f}, {e['ci95'][1]:+.{d}f}] p={e['p']:.4f}" + (f" pH={e['p_holm']:.4f}" if "p_holm" in e else "")
