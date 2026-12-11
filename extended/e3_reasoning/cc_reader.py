"""E3c: exact CFA (leave-one-out) and ContextCite-32 on a further open-weight reader.
Self-contained port of experiments/repro/e1_spark/probe_loo.py + sweep.py: chat template, greedy decoding,
48 new tokens, stable passage numbers; ContextCite = 32 random ablation masks (official seeds), logit of the
fixed full-context answer, Lasso(alpha=0.01).  Questions in S150 order; resumable; one machine per reader.

  python3 cc_reader.py --model microsoft/Phi-4-mini-instruct --out cc_phi4mini.jsonl [--limit N] [--deadline EPOCH]
"""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np, torch, transformers
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common")); sys.path.insert(0, str(HERE))
from cfa_lib import metrics, normalize, token_f1, exact_cfa_score, rank, budget_select

QA = ("Answer the question using the numbered context passages below. "
      "Reply with ONLY the short answer (a few words, a name, a number, or yes/no). Do not explain.\n\n")
BUDGETS = [256, 512, 768]


def stable_context(fr, keep): return "\n".join(f"[{i + 1}] {f['title']}: {f['text']}" for i, f in enumerate(fr) if i in keep)


def chat(tok, q, fr, keep):
    user = f"{QA}Context:\n{stable_context(fr, keep)}\n\nQuestion: {q}\nAnswer:"
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def ids_of(tok, text): return tok.encode(text, add_special_tokens=False)


def official_masks(n, m): return np.stack([np.random.RandomState(seed).choice([False, True], size=m, p=[0.5, 0.5]) for seed in range(n)])


def gen(model, tok, seqs, bs, max_new):
    """Greedy generation; sequences sorted by length inside the call to limit padding. Returns answers and response ids."""
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i])); ans = [None] * len(seqs); resp = [None] * len(seqs)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]; batch = [seqs[i] for i in idx]; w = max(map(len, batch))
        ids = torch.tensor([[tok.pad_token_id] * (w - len(x)) + x for x in batch], device=model.device)
        am = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in batch], device=model.device)
        with torch.inference_mode():
            out = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=EOS)
        for i, row in zip(idx, out[:, w:]):
            resp[i] = row.tolist(); ans[i] = tok.decode(row, skip_special_tokens=True).strip()
    return ans, resp


def response_logits(model, tok, prompts, resp, bs):
    """Per-token logit (log p - log(1-p)) of the fixed response under each ablated prompt."""
    vals = []; L = len(resp); base = model.get_decoder() if hasattr(model, "get_decoder") else model.model; head = model.get_output_embeddings()
    for s in range(0, len(prompts), bs):
        seqs = [ids_of(tok, p) + resp for p in prompts[s:s + bs]]; w = max(map(len, seqs))
        ids = torch.tensor([[tok.pad_token_id] * (w - len(x)) + x for x in seqs], device=model.device)
        am = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in seqs], device=model.device)
        with torch.inference_mode():
            h = base(input_ids=ids, attention_mask=am).last_hidden_state[:, -(L + 1):-1]
            lp = torch.log_softmax(head(h).float(), dim=-1)
        lab = torch.tensor(resp, device=model.device)[None, :, None].expand(len(seqs), -1, -1)
        c = lp.gather(-1, lab).squeeze(-1); pr = c.exp().clamp(max=1 - 1e-7)
        vals.append((c - torch.log1p(-pr)).cpu().numpy())
    return np.concatenate(vals, 0)


def main():
    global EOS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--pools", default=str(HERE / "cc_input.jsonl"))
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--limit", type=int); ap.add_argument("--deadline", type=float, default=0)
    ap.add_argument("--memfrac", type=float, default=0.0); a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "mps"
    if dev == "cuda" and a.memfrac: torch.cuda.set_per_process_memory_fraction(a.memfrac)
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float16).to(dev).eval()
    EOS = [tok.eos_token_id] + [i for i in (tok.convert_tokens_to_ids(t) for t in ("<|end|>", "<|im_end|>", "<|end_of_text|>", "<|eot_id|>")) if isinstance(i, int) and i >= 0 and i != tok.unk_token_id]
    EOS = sorted(set(EOS))
    rows = [json.loads(x) for x in open(a.pools)]
    if a.limit: rows = rows[:a.limit]
    out = Path(a.out); done = {json.loads(l)["question_group"] for l in open(out)} if out.exists() else set(); t0 = time.time()
    with out.open("a") as stream:
        for pos, p in enumerate(rows, 1):
            g = p["question_group"]
            if g in done: continue
            if a.deadline and time.time() > a.deadline: print("DEADLINE reached; stopping at question boundary", pos - 1, flush=True); break
            fr = p["fragments"]; m = len(fr); q = p["question"]; allidx = set(range(m)); bge = np.array(p["bge"], float); t1 = time.time()
            full_ids = ids_of(tok, chat(tok, q, fr, allidx))
            (full,), (fresp,) = gen(model, tok, [full_ids], 1, 48)
            resp = [t for t in fresp if t not in EOS and t != tok.pad_token_id] or [tok.eos_token_id]
            dels, _ = gen(model, tok, [ids_of(tok, chat(tok, q, fr, allidx - {i})) for i in range(m)], a.bs, 48)
            masks = official_masks(32, m)
            tl = response_logits(model, tok, [chat(tok, q, fr, set(np.where(mk)[0].tolist())) for mk in masks], resp, a.bs)
            lsp = -np.logaddexp(0, -tl).sum(1); seq_logit = lsp - np.log1p(-np.exp(np.minimum(lsp, -1e-12)))
            reg = make_pipeline(StandardScaler(), Lasso(alpha=0.01, random_state=0, fit_intercept=True))
            with np.errstate(all="ignore"): reg.fit(masks.astype(np.float32), seq_logit / len(resp))
            sc, la = reg.named_steps["standardscaler"], reg.named_steps["lasso"]; cc = (la.coef_ / np.where(sc.scale_ == 0, 1, sc.scale_)) * len(resp)
            exact = np.array(exact_cfa_score(full, dels))
            rk = {"bge": rank(bge, bge), "cfa_exact": rank(exact, bge), "contextcite32": rank(cc, bge)}
            memo = {}
            def ntok(idxs):
                k = tuple(idxs)
                if k not in memo: memo[k] = len(ids_of(tok, stable_context(fr, set(idxs))))
                return memo[k]
            sels = {f"{n}_tok{B}": budget_select(r, ntok, B) for n, r in rk.items() for B in BUDGETS}
            uniq = sorted({tuple(s) for s in sels.values()})
            sa, _ = gen(model, tok, [ids_of(tok, chat(tok, q, fr, set(s))) for s in uniq], a.bs, 48); sa = dict(zip(uniq, sa))
            row = {"question_group": g, "dataset": p["dataset"], "golds": p["golds"], "gold_idxs": p["gold_idxs"], "pool_size": m,
                   "full_answer": full, "full_metrics": metrics(full, p["golds"]), "delete_answers": dels, "delete_metrics": [metrics(d, p["golds"]) for d in dels],
                   "delete_changes": [normalize(d) != normalize(full) for d in dels], "contextcite32": cc.tolist(), "exact": exact.tolist(), "response_tokens": len(resp),
                   "prompt_tokens": len(full_ids), "full_context_tokens": ntok(list(range(m))),
                   "methods": {k: {**metrics(sa[tuple(s)], p["golds"]), "answer": sa[tuple(s)], "selected_idxs": s, "context_tokens": ntok(s)} for k, s in sels.items()}}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n"); stream.flush()
            print(f"[{pos}/{len(rows)}] {g} m={m} full={full!r} flips={int(sum(row['delete_changes']))} {time.time()-t1:.0f}s total {time.time()-t0:.0f}s", flush=True)
    meta = {"model": a.model, "model_commit": getattr(model.config, "_commit_hash", None), "device": dev, "torch": torch.__version__, "transformers": transformers.__version__,
            "dtype": str(model.dtype), "seed": 0, "batch_size": a.bs, "max_new_tokens": 48, "num_masks": 32, "budgets": BUDGETS, "finished_unix": time.time(),
            "pools_sha256": hashlib.sha256(Path(a.pools).read_bytes()).hexdigest()}
    Path(str(out).replace(".jsonl", ".metadata.json")).write_text(json.dumps(meta, indent=1) + "\n"); print("DONE", flush=True)


if __name__ == "__main__":
    main()
