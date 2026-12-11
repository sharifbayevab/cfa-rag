"""E3b: local reasoning reader Qwen/Qwen3-8B with thinking enabled, Hugging Face
transformers on the Spark, batched sampling with the decoding recommended for thinking mode (temperature 0.6,
top-p 0.95, top-k 20), up to 2048 new tokens, final answer = text after </think>.
Run A: full context x3 (first = canonical, two repeats for the sampling noise floor) + all single deletions.
Run B (new random draws): full context + deletions required by HARM / CONT / RAND-M computed from run A.
Questions in S150 order, resumable, stops at a question boundary at the deadline."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cfa_lib import metrics
from e3b_ollama import prompt, rules
MODEL = "Qwen/Qwen3-8B"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=90); ap.add_argument("--deadline", type=float, default=0); ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--memfrac", type=float, default=0.3); ap.add_argument("--out", default="e3b_qwen3_8b_think_hf.jsonl"); a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.memfrac)
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    end_think = tok.convert_tokens_to_ids("</think>")

    def gen(texts, seed):
        torch.manual_seed(seed); out = [None] * len(texts)
        seqs = [tok.encode(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False) for t in texts]
        order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
        for s in range(0, len(order), a.bs):
            idx = order[s:s + a.bs]; batch = [seqs[i] for i in idx]; w = max(map(len, batch))
            ids = torch.tensor([[tok.pad_token_id] * (w - len(x)) + x for x in batch], device="cuda"); am = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in batch], device="cuda")
            with torch.inference_mode():
                o = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=2048, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id)
            for i, row in zip(idx, o[:, w:]):
                row = row.tolist(); n_new = sum(t != tok.pad_token_id for t in row)
                if end_think in row:
                    k = len(row) - 1 - row[::-1].index(end_think); ans = tok.decode(row[k + 1:], skip_special_tokens=True).strip(); closed = True
                else: ans = ""; closed = False
                out[i] = {"answer": ans, "new_tokens": n_new, "think_closed": closed}
        return out

    rows = [json.loads(x) for x in open(HERE / "cc_input.jsonl")][:a.limit]; out = HERE / a.out
    done = {json.loads(l)["question_group"] for l in open(out)} if out.exists() else set(); t0 = time.time()
    with open(out, "a") as stream:
        for pos, p in enumerate(rows, 1):
            g = p["question_group"]
            if g in done: continue
            if a.deadline and time.time() > a.deadline: print("DEADLINE; stop at question boundary", pos - 1, flush=True); break
            fr = p["fragments"]; m = len(fr); q = p["question"]; allidx = list(range(m)); t1 = time.time()
            sd = lambda run: int(hashlib.sha256(f"{run}|{g}".encode()).hexdigest()[:8], 16) % (2**31)
            ja = [-1, -1, -1] + list(range(m)); res = gen([prompt(q, fr, [x for x in allidx if x != j]) for j in ja], sd("A"))
            full = res[0]["answer"]; dels = [r["answer"] for r in res[3:]]
            v = {"cf": metrics(full, p["golds"])["cover"], "dc": np.array([metrics(d, p["golds"])["cover"] for d in dels]), "ans": full}
            R = rules("hf-qwen3-8b-think", g, v, p, np.array(p["bge"], float))
            jb = [-1] + sorted({i for k in R for i in R[k]}); rb = gen([prompt(q, fr, [x for x in allidx if x != j]) for j in jb], sd("B"))
            allr = res + rb
            row = {"question_group": g, "dataset": p["dataset"], "golds": p["golds"], "pool_size": m, "A_full": [r["answer"] for r in res[:3]], "A_dels": dels, "rules": R,
                   "B_full": rb[0]["answer"], "B_dels": {str(j): r["answer"] for j, r in zip(jb[1:], rb[1:])}, "new_tokens_mean": float(np.mean([r["new_tokens"] for r in allr])),
                   "think_not_closed": sum(not r["think_closed"] for r in allr), "empty": sum(not r["answer"] for r in allr), "calls": len(allr)}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n"); stream.flush()
            print(f"[{pos}/{len(rows)}] {g} m={m} full={row['A_full']!r} harm={R['HARM']} tok={row['new_tokens_mean']:.0f} {time.time()-t1:.0f}s total {time.time()-t0:.0f}s", flush=True)
    meta = {"model": MODEL, "model_commit": getattr(model.config, "_commit_hash", None), "torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
            "decoding": "do_sample temperature 0.6 top_p 0.95 top_k 20 max_new_tokens 2048 enable_thinking=True", "batch_size": a.bs, "finished_unix": time.time()}
    (HERE / a.out.replace(".jsonl", ".metadata.json")).write_text(json.dumps(meta, indent=1) + "\n"); print("DONE", flush=True)


if __name__ == "__main__":
    main()
