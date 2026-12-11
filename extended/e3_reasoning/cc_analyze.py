"""E3c analysis: exact CFA vs ContextCite-32 at matched reader tokens on further open-weight readers."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import jl
from cfa_lib import boot_indices
from alib import auc, nm, md, mc, f, f3
OUT = {}
for name in sys.argv[1:]:
    rows = jl(HERE / f"{name}.jsonl"); ds = np.array([r["dataset"] for r in rows]); bi = boot_indices(ds, 2000, 0); B = (256, 512, 768)
    arm = lambda a, k="cover": np.mean([[r["methods"][f"{a}_tok{b}"][k] for r in rows] for b in B], axis=0)
    full = np.array([r["full_metrics"]["cover"] for r in rows])
    o = {"n": len(rows), "per_dataset_n": {d: int((ds == d).sum()) for d in sorted(set(ds))}, "full": {k: mc([r["full_metrics"][k] for r in rows], bi) for k in ("cover", "em", "f1")}, "full_context_tokens": float(np.mean([r["full_context_tokens"] for r in rows])),
         "arms_mean_over_budgets": {a: {"cover": mc(arm(a), bi), "em": mc(arm(a, "em"), bi)} for a in ("bge", "cfa_exact", "contextcite32")},
         "per_budget_cover": {f"{a}_tok{b}": float(np.mean([r["methods"][f"{a}_tok{b}"]["cover"] for r in rows]) * 100) for a in ("bge", "cfa_exact", "contextcite32") for b in B},
         "contrasts": {"cfa_exact-contextcite32": md(arm("cfa_exact"), arm("contextcite32"), bi), "cfa_exact-bge": md(arm("cfa_exact"), arm("bge"), bi), "contextcite32-bge": md(arm("contextcite32"), arm("bge"), bi),
                       "cfa_exact-contextcite32 (EM)": md(arm("cfa_exact", "em"), arm("contextcite32", "em"), bi), "cfa_exact-full": md(arm("cfa_exact"), full, bi), "contextcite32-full": md(arm("contextcite32"), full, bi)},
         "calls_per_question": {"cfa_exact": float(np.mean([r["pool_size"] + 1 for r in rows])), "contextcite32": 33.0}, "change_rate": float(np.mean([np.mean(r["delete_changes"]) for r in rows])),
         "auc_cc_for_loo_change": nm([auc(r["delete_changes"], np.array(r["contextcite32"])) for r in rows], bi), "auc_abs_cc_for_loo_change": nm([auc(r["delete_changes"], np.abs(r["contextcite32"])) for r in rows], bi),
         "role_counts": {}}
    for r in rows:
        cf = r["full_metrics"]["cover"]
        for d, c in zip(r["delete_metrics"], r["delete_changes"]):
            k = "supporting" if d["cover"] < cf else "harmful" if d["cover"] > cf else "brittle" if c else "inert"; o["role_counts"][k] = o["role_counts"].get(k, 0) + 1
    try: o["metadata"] = json.load(open(HERE / f"{name}.metadata.json"))
    except Exception: pass
    OUT[name] = o
    print(f"== {name}: n={o['n']} {o['per_dataset_n']} full cover {f(o['full']['cover'])} tokens {o['full_context_tokens']:.0f} roles {o['role_counts']}")
    print("   arms:", {a: f(v["cover"]) for a, v in o["arms_mean_over_budgets"].items()}); print("   per budget:", {k: round(v, 1) for k, v in o["per_budget_cover"].items()})
    print("   contrasts:", {k: f(v) for k, v in o["contrasts"].items()}); print("   AUC CC->LOO change:", f3(o["auc_cc_for_loo_change"]), "|abs|", f3(o["auc_abs_cc_for_loo_change"]), "calls", o["calls_per_question"])
json.dump(OUT, open(HERE / "cc_results.json", "w"), indent=1)
