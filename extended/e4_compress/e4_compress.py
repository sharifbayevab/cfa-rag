"""E4 offline step: Provence (thresholds 0.1, 0.5) and LLMLingua-2 on the datasets' pools of Q450.
Titles are always kept; each passage text is compressed; passages with no retained text are dropped.
LLMLingua-2 is matched to the actual o200k reader tokens of the rendered Provence context by a short search over its rate.
  python3 e4_compress.py provence | llmlingua      (separate processes: one model on the GPU at a time)"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import rlib
from cfa_lib import load_pools
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
THR = [0.1, 0.5]
P = load_pools(); qs = sorted(P)
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def render_c(items): return "\n".join(f"[{n}] {t}: {x}" for n, (i, t, x) in enumerate(items, 1))
def ntok(items): return len(enc.encode(render_c(items)))


def provence():
    from transformers import AutoModel
    model = AutoModel.from_pretrained("naver/provence-reranker-debertav3-v1", trust_remote_code=True).to(DEV).eval()
    out = open(HERE / "provence.jsonl", "a"); done = {json.loads(l)["q"] for l in open(HERE / "provence.jsonl")} if (HERE / "provence.jsonl").exists() else set(); t0 = time.time()
    for n, q in enumerate(qs, 1):
        if q in done: continue
        p = P[q]; fr = p["fragments"]; row = {"q": q}
        for thr in THR:
            r = model.process(p["question"], [[f["text"] for f in fr]], title=[[f["title"] for f in fr]], threshold=thr, always_select_title=True, reorder=False, batch_size=32, enable_warnings=False) \
                if False else model.process([p["question"]], [[f"{f['title']}. {f['text']}" for f in fr]], title="first_sentence", threshold=thr, always_select_title=True, reorder=False, batch_size=32, enable_warnings=False)
            pruned = r["pruned_context"][0]; scores = r["reranking_score"][0]; items = []
            for f, txt in zip(fr, pruned):
                txt = txt.strip(); pref = f"{f['title']}."
                body = txt[len(pref):].strip() if txt.startswith(pref) else txt
                if body: items.append((f["idx"], f["title"], body))
            row[f"thr{thr}"] = {"items": items, "tokens": ntok(items), "rerank": [float(s) for s in scores], "raw": pruned}
        out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
        if n % 25 == 0: print(n, f"{time.time()-t0:.0f}s", row["thr0.1"]["tokens"], row["thr0.5"]["tokens"], flush=True)
    print("provence done")


def llmlingua():
    from llmlingua import PromptCompressor
    comp = PromptCompressor(model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank", use_llmlingua2=True, device_map=DEV)
    prov = {json.loads(l)["q"]: json.loads(l) for l in open(HERE / "provence.jsonl")}
    out = open(HERE / "llmlingua2.jsonl", "a"); done = {json.loads(l)["q"] for l in open(HERE / "llmlingua2.jsonl")} if (HERE / "llmlingua2.jsonl").exists() else set(); t0 = time.time()
    for n, q in enumerate(qs, 1):
        if q in done: continue
        p = P[q]; fr = p["fragments"]; row = {"q": q}; texts = [f["text"] for f in fr]; full_tok = ntok([(f["idx"], f["title"], f["text"]) for f in fr])
        def run(rate):
            r = comp.compress_prompt(texts, rate=float(min(max(rate, 0.01), 1.0)), use_context_level_filter=False, use_token_level_filter=True, force_tokens=["\n"], drop_consecutive=True)
            cl = r["compressed_prompt_list"]; assert len(cl) == len(fr)
            return [(f["idx"], f["title"], c.strip()) for f, c in zip(fr, cl) if c.strip()]
        for thr in THR:
            T = prov[q][f"thr{thr}"]["tokens"]; title_tok = ntok([(f["idx"], f["title"], "") for f in fr])
            rate = max(0.02, (T - title_tok) / max(1, full_tok - title_tok)); best = None; lo, hi = 0.0, 1.0
            for it in range(6):   # search the rate so that actual reader tokens are as close to T as possible without exceeding T by more than 2%
                items = run(rate); t = ntok(items)
                if best is None or abs(t - T) < abs(best[1] - T): best = (items, t, rate)
                if abs(t - T) <= 0.02 * T: break
                if t > T: hi = rate
                else: lo = rate
                rate = (lo + hi) / 2
            row[f"thr{thr}"] = {"items": best[0], "tokens": best[1], "rate": best[2], "target": T}
        out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
        if n % 25 == 0: print(n, f"{time.time()-t0:.0f}s", {k: (v["tokens"], v["target"]) for k, v in row.items() if k != "q"}, flush=True)
    print("llmlingua done")


if __name__ == "__main__":
    {"provence": provence, "llmlingua": llmlingua}[sys.argv[1]]()
