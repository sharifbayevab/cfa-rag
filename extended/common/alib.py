"""Shared analysis helpers for the extended experiments (no model calls)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rlib import REPRO
from cfa_lib import metrics, normalize, boot_indices, holm
from e6_lib import contains


def auc(y, s):
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def nm(a, bi):
    """nan-aware mean over informative questions with question bootstrap."""
    a = np.asarray(a, float)
    if np.all(np.isnan(a)): return {"mean": float("nan"), "ci95": [float("nan")] * 2, "n": 0}
    with np.errstate(all="ignore"):
        boots = np.array([np.nanmean(a[i]) for i in bi])
    return {"mean": float(np.nanmean(a)), "ci95": [float(x) for x in np.nanpercentile(boots, [2.5, 97.5])], "n": int((~np.isnan(a)).sum())}


def nmd(a, b, bi):
    d = np.asarray(a, float) - np.asarray(b, float); e = nm(d, bi)
    with np.errstate(all="ignore"):
        boots = np.array([np.nanmean(d[i]) for i in bi]); boots = boots[~np.isnan(boots)]
    e["p"] = float(max(2 * min(np.mean(boots <= 0), np.mean(boots >= 0)), 1 / len(bi))) if len(boots) else float("nan")
    return e


def md(a, b, bi, scale=100.0):
    """Paired difference of per-question arrays (all questions), in points."""
    d = (np.asarray(a, float) - np.asarray(b, float)) * scale; boots = d[bi].mean(1)
    p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
    return {"est": float(d.mean()), "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])], "p": float(min(1.0, max(p, 1 / len(bi))))}


def mc(a, bi, scale=100.0):
    a = np.asarray(a, float) * scale; boots = a[bi].mean(1)
    return {"est": float(a.mean()), "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])]}


def f(e, d=1):
    k = "est" if "est" in e else "mean"
    s = f"{e[k]:+.{d}f} [{e['ci95'][0]:+.{d}f}, {e['ci95'][1]:+.{d}f}]"
    if "p" in e: s += f" p={e['p']:.4f}"
    if "p_holm" in e: s += f" pH={e['p_holm']:.4f}"
    return s


def f3(e): return f"{e['mean']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}] n={e.get('n', '')}"


def role_arrays(full, dels, golds, kind_fn=None):
    """cf, dc (cover-EM unless kind_fn given), change flags."""
    c = kind_fn or (lambda a: metrics(a, golds)["cover"])
    cf = c(full); dc = np.array([c(d) for d in dels]); ch = np.array([normalize(d) != normalize(full) for d in dels])
    return cf, dc, ch


def role_names(cf, dc, ch):
    return np.array(["supporting" if d < cf else "harmful" if d > cf else "brittle" if c else "inert" for d, c in zip(dc, ch)])


def audit(qs, bi, rules_of, corr_full_B, corr_del_B, keys=("HARM", "CONT", "RANDM")):
    """Harm audit over the listed questions for ONE reader. rules_of[q] -> {rule: [idx]}; corr_del_B(q, i) -> correctness of the run-B answer after deleting i."""
    D = {k: np.zeros(len(qs)) for k in keys}; fire = {k: np.zeros(len(qs), bool) for k in keys}
    for n, q in enumerate(qs):
        R = rules_of[q]; cb = corr_full_B(q)
        for k in keys:
            if R.get(k):
                D[k][n] = np.mean([corr_del_B(q, i) - cb for i in R[k]]); fire[k][n] = True
    return D, fire


def audit_summary(Ds, fires, bi):
    """Ds: list over readers of D dicts (same question order).  Pooled = mean over readers, question-clustered bootstrap."""
    out = {}
    stack = lambda k: np.mean([D[k] for D in Ds], axis=0)
    for k in Ds[0]: out[k] = md(stack(k), 0, bi)
    out["T1_HARM-CONT"] = md(stack("HARM"), stack("CONT"), bi); out["T2_HARM-RANDM"] = md(stack("HARM"), stack("RANDM"), bi)
    adj = holm({k: out[k]["p"] for k in ("T1_HARM-CONT", "T2_HARM-RANDM")})
    for k in adj: out[k]["p_holm"] = adj[k]
    out["n_fire"] = {k: int(sum(fr[k].sum() for fr in fires)) for k in fires[0]}
    out["HARM_fixed"] = int(sum((D["HARM"][fr["HARM"]] > 0).sum() for D, fr in zip(Ds, fires))); out["HARM_broke"] = int(sum((D["HARM"][fr["HARM"]] < 0).sum() for D, fr in zip(Ds, fires)))
    out["CONT_fixed"] = int(sum((D["CONT"][fr["CONT"]] > 0).sum() for D, fr in zip(Ds, fires))); out["CONT_broke"] = int(sum((D["CONT"][fr["CONT"]] < 0).sum() for D, fr in zip(Ds, fires)))
    out["RANDM_mean_delta_on_harm_q_pp"] = float(np.mean(np.concatenate([D["RANDM"][fr["HARM"]] for D, fr in zip(Ds, fires)])) * 100) if out["n_fire"]["HARM"] else float("nan")
    return out


class Judge:
    """Semantic-judge correctness from the E1 single-format caches (J1 and J2)."""
    def __init__(self, work):
        from e1_judge_shim import parse
        self.S = {}
        for j in ("J1", "J2", "J3"):
            self.S[j] = {}
            p = Path(work) / f"e1_judges/single_{j}.jsonl"
            if p.exists():
                for r in map(json.loads, open(p)):
                    v = parse(r["answer"], ["correct"]); self.S[j][r["k"][2]] = v[0] if v else 0
    def has(self, q, a, js=("J1", "J2")): k = json.dumps([q, a], ensure_ascii=False); return all(k in self.S[j] for j in js)
    def both(self, q, a, js=("J1", "J2")): k = json.dumps([q, a], ensure_ascii=False); return float(all(bool(self.S[j][k]) for j in js))
    def has23(self, q, a): return self.has(q, a, ("J2", "J3"))
    def both23(self, q, a): return self.both(q, a, ("J2", "J3"))
