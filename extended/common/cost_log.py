"""Build COST_LOG.md from COST_LEDGER.jsonl (every API call of the extended experiments)."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rlib import LEDGER, WORK, PRICE, jl
agg = {}
for r in jl(LEDGER):
    a = agg.setdefault((r["exp"], r["model"]), [0, 0, 0, 0, 0.0]); a[0] += 1; a[1] += r["in"]; a[2] += r["cached"]; a[3] += r["out"]; a[4] += r["usd"]
lines = ["# API cost log, CFA extended experiments", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `COST_LEDGER.jsonl` (one row per API call, token usage as returned by the provider).",
         "Cost = tokens x price per million from the project records; prices of `gemini-3.5-flash` and `deepseek-v4-pro` are assumptions, so the total is an estimate. Budget cap $35.", "",
         "| Experiment | Model | Calls | Input tok | Cached input | Output tok (incl. reasoning) | Price in / cached / out ($/M) | Est. cost ($) |", "|---|---|---:|---:|---:|---:|---|---:|"]
tot = 0.0; per = {}
for (e, m), a in sorted(agg.items()):
    lines.append(f"| {e} | {m} | {a[0]} | {a[1]:,} | {a[2]:,} | {a[3]:,} | {PRICE[m][0]} / {PRICE[m][1]} / {PRICE[m][2]} | {a[4]:.2f} |"); tot += a[4]; per[e] = per.get(e, 0) + a[4]
lines += ["", "| Experiment | Est. cost ($) |", "|---|---:|"] + [f"| {e} | {v:.2f} |" for e, v in sorted(per.items())] + [f"| **Total** | **{tot:.2f}** |", "",
          "Local runs (no API cost): BM25 index and search (Spark CPU), bge reranking, Provence and LLMLingua-2 (Mac), ContextCite readers and the Qwen3-8B thinking reader (Spark GPU)."]
(WORK / "COST_LOG.md").write_text("\n".join(lines) + "\n"); print(f"total ${tot:.2f}", {e: round(v, 2) for e, v in per.items()})
