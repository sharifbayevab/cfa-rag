import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import load_cache, s150, sel_del, jl
from cfa_lib import load_pools
from pool_reader_analysis import analyze
import os
M = os.environ.get("E3_MODEL", "gpt-5-mini-2025-08-07"); TAG = "e3a" if M.startswith("gpt") else "e3a2"; RN = "openai-gpt-5-mini" if M.startswith("gpt") else "gemini-gemini-2.5-flash"
P = load_pools(); qs = s150(P); C = load_cache(HERE / f"{TAG}_answers.jsonl"); m = lambda q: len(P[q]["fragments"])
rows = jl(HERE / f"{TAG}_answers.jsonl"); rt = [r["meta"]["reasoning"] for r in rows]; fin = [r["meta"]["finish"] for r in rows]
extra = {"model": M, "calls": len(rows), "reasoning_tokens_mean": float(np.mean(rt)), "reasoning_tokens_median": float(np.median(rt)), "finish_not_stop": sum(x != "stop" for x in fin), "empty_answers": sum(not r["answer"] for r in rows),
         "calls_A": sum(r["k"][1] == "A" for r in rows), "calls_B": sum(r["k"][1] == "B" for r in rows)}
print(extra)
out = analyze(RN, qs, P, {q: C[[M, "A", q, list(range(m(q)))]] for q in qs}, {q: [C[[M, "A", q, sel_del(m(q), i)]] for i in range(m(q))] for q in qs},
              {q: C[[M, "B", q, list(range(m(q)))]] for q in qs}, lambda q, i: C[[M, "B", q, sel_del(m(q), i)]], extra, judge_dump=HERE / f"{TAG}_judge_items.jsonl")
json.dump(out, open(HERE / f"{TAG}_results.json", "w"), indent=1)
