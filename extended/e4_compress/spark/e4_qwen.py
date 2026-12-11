"""E4 on the local reader Qwen3-4B-Instruct-2507 (HF, Spark): Provence, LLMLingua-2 and selection arms matched to the
actual reader tokens (Qwen tokenizer) of the Provence context.  HF stack of the paper: chat template, greedy, 48 new
tokens, stable passage numbers.  Rankings: experiments/repro/inputs_e6/e6_plan.jsonl (fresh LOO of this reader)."""
import json, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = Path(__file__).resolve().parent
QA = ("Answer the question using the numbered context passages below. "
      "Reply with ONLY the short answer (a few words, a name, a number, or yes/no). Do not explain.\n\n")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"; THR = ["0.1", "0.5"]; ARMS = {"bge": "bge", "anscont": "anscont_bge", "cfa_transfer": "cfa_transfer_bge", "cfa_exact": "cfa_exact_bge"}
jl = lambda p: [json.loads(x) for x in open(p) if x.strip()]
torch.manual_seed(0); torch.cuda.set_per_process_memory_fraction(0.35)
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
pools = {r["question_group"]: r for r in jl(HERE / "pools_all.jsonl")}; plan = {r["question_group"]: r for r in jl(HERE / "e6_plan.jsonl")}
prov = {r["q"]: r for r in jl(HERE / "provence.jsonl")}; ll = {r["q"]: r for r in jl(HERE / "llmlingua2.jsonl")}
ctx = lambda items: "\n".join(f"[{i + 1}] {t}: {x}" for i, t, x in items)
nt = lambda items: len(tok.encode(ctx(items), add_special_tokens=False))
out = HERE / "e4_qwen_answers.jsonl"; done = {json.loads(l)["q"] for l in open(out)} if out.exists() else set(); t0 = time.time()
with open(out, "a") as stream:
    for n, q in enumerate(sorted(pools), 1):
        if q in done: continue
        p = pools[q]; fr = p["fragments"]; orig = lambda idxs: [(i, fr[i]["title"], fr[i]["text"]) for i in sorted(idxs)]
        arms = {"full": orig(range(len(fr)))}
        for t in THR:
            arms[f"provence@{t}"] = [tuple(x) for x in prov[q][f"thr{t}"]["items"]]; arms[f"llmlingua2@{t}"] = [tuple(x) for x in ll[q][f"thr{t}"]["items"]]; T = nt(arms[f"provence@{t}"])
            for a, rk in ARMS.items():
                sel = []
                for i in plan[q]["rankings"][rk]:
                    if nt(orig(sel + [i])) <= T: sel.append(i)
                if not sel: sel = [min(plan[q]["rankings"][rk], key=lambda i: nt(orig([i])))]
                arms[f"{a}@{t}"] = orig(sel)
        names = sorted(arms, key=lambda k: -nt(arms[k]))
        seqs = [tok.encode(tok.apply_chat_template([{"role": "user", "content": f"{QA}Context:\n{ctx(arms[k])}\n\nQuestion: {p['question']}\nAnswer:"}], tokenize=False, add_generation_prompt=True), add_special_tokens=False) for k in names]
        ans = []
        for s in range(0, len(seqs), 16):
            b = seqs[s:s + 16]; w = max(map(len, b)); ids = torch.tensor([[tok.pad_token_id] * (w - len(x)) + x for x in b], device="cuda"); am = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in b], device="cuda")
            with torch.inference_mode(): o = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
            ans += [a.strip() for a in tok.batch_decode(o[:, w:], skip_special_tokens=True)]
        for k, a in zip(names, ans): stream.write(json.dumps({"q": q, "arm": k, "answer": a, "tokens": nt(arms[k]), "n_passages": len(arms[k]), "kept": [x[0] for x in arms[k]]}, ensure_ascii=False) + "\n")
        stream.flush()
        if n % 25 == 0: print(n, f"{time.time()-t0:.0f}s", flush=True)
print("DONE", flush=True)
