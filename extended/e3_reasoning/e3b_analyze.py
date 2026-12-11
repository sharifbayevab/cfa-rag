import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import jl
from cfa_lib import load_pools, normalize, metrics
from pool_reader_analysis import analyze
P = load_pools(); rows = jl(HERE / "e3b_qwen3_8b_think_hf.jsonl"); R = {r["question_group"]: r for r in rows}; qs = [r["question_group"] for r in rows]
rep = [normalize(a) == normalize(r["A_full"][0]) for r in rows for a in r["A_full"][1:]]; repc = [metrics(a, r["golds"])["cover"] == metrics(r["A_full"][0], r["golds"])["cover"] for r in rows for a in r["A_full"][1:]]
extra = {"model": "Qwen/Qwen3-8B thinking (HF, Spark)", "calls": int(sum(r["calls"] for r in rows)), "new_tokens_mean": float(np.mean([r["new_tokens_mean"] for r in rows])), "think_not_closed": int(sum(r["think_not_closed"] for r in rows)),
         "empty": int(sum(r["empty"] for r in rows)), "full_repeat_same_normalized": float(np.mean(rep)), "full_repeat_cover_agree": float(np.mean(repc)),
         "per_dataset_n": {d: sum(r["dataset"] == d for r in rows) for d in ("2wiki", "hotpotqa", "musique")}}
try: extra["metadata"] = json.load(open(HERE / "e3b_qwen3_8b_think_hf.metadata.json"))
except Exception: pass
print(extra)
out = analyze("hf-qwen3-8b-think", qs, P, {q: R[q]["A_full"][0] for q in qs}, {q: R[q]["A_dels"] for q in qs}, {q: R[q]["B_full"] for q in qs}, lambda q, i: R[q]["B_dels"][str(i)], extra, judge_dump=HERE / "e3b_judge_items.jsonl")
json.dump(out, open(HERE / "e3b_results.json", "w"), indent=1)
