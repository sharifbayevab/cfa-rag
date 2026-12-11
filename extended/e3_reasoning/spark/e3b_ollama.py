"""E3b: local reasoning reader, Qwen3-8B with thinking (Ollama tag qwen3:8b, think=true)
Sampling as recommended for thinking mode (temperature 0.6, top-p 0.95, top-k 20), seed from the hash of
(run, question, deleted index, repeat).  Run A: full LOO + two extra full-context repeats.  Run B (other seeds):
full context + deletions required by HARM / CONT / RAND-M computed from run A.  Questions in S150 order, resumable."""
import argparse, hashlib, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cfa_lib import metrics, normalize
from e6_lib import contains
QA = ("Answer the question using the numbered context passages below. "
      "Reply with ONLY the short answer (a few words, a name, a number, or yes/no). Do not explain.\n\n")
MODEL = "qwen3:8b"; K = 3


def prompt(q, fr, idxs): return f"{QA}Context:\n" + "\n".join(f"[{n}] {fr[i]['title']}: {fr[i]['text']}" for n, i in enumerate(idxs, 1)) + f"\n\nQuestion: {q}\nAnswer:"


def call(text, seed):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}], "think": True, "stream": False,
            "options": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed, "num_predict": 2048, "num_ctx": 8192}}
    for attempt in range(5):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900))
            msg = r["message"]; return {"answer": (msg.get("content") or "").strip(), "thinking_chars": len(msg.get("thinking") or ""), "eval_count": r.get("eval_count"), "prompt_eval_count": r.get("prompt_eval_count"), "done_reason": r.get("done_reason")}
        except Exception as e:
            err = e; time.sleep(5 * (attempt + 1))
    raise RuntimeError(str(err)[:200])


def seed_of(*a): return int(hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:8], 16) % (2**31)


def rules(reader, q, v, p, b):
    fr = p["fragments"]; m = len(fr); harm = v["dc"] > v["cf"]; wrong = v["cf"] == 0
    gold = np.array([f["is_gold"] for f in fr], bool); out = {"HARM": [], "CONT": [], "RANDM": []}
    rng = np.random.default_rng(int(hashlib.sha256(f"c1confirm|{reader}|{q}".encode()).hexdigest()[:16], 16))
    if harm.any():
        c = np.where(harm)[0]; out["HARM"] = [int(c[np.argmin(b[c])])]
        cand = sorted(int(i) for i in range(m) if not gold[i] and not harm[i]) or sorted(int(i) for i in range(m) if not harm[i])
        out["RANDM"] = [int(x) for x in rng.permutation(cand)[:K]]
    cont = contains(v["ans"], fr) * wrong
    if cont.max() > 0.5:
        c = np.where(cont > 0.5)[0]; out["CONT"] = [int(c[np.argmin(b[c])])]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=90); ap.add_argument("--deadline", type=float, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="e3b_qwen3_8b_think.jsonl"); a = ap.parse_args()
    rows = [json.loads(x) for x in open(HERE / "cc_input.jsonl")][:a.limit]; out = HERE / a.out
    done = {json.loads(l)["question_group"] for l in open(out)} if out.exists() else set(); t0 = time.time()
    with open(out, "a") as stream, ThreadPoolExecutor(a.workers) as ex:
        for pos, p in enumerate(rows, 1):
            g = p["question_group"]
            if g in done: continue
            if a.deadline and time.time() > a.deadline: print("DEADLINE; stop at question boundary", pos - 1, flush=True); break
            fr = p["fragments"]; m = len(fr); q = p["question"]; allidx = list(range(m)); t1 = time.time()
            jobs = [("A", -1, 0), ("A", -1, 1), ("A", -1, 2)] + [("A", i, 0) for i in range(m)]
            res = list(ex.map(lambda j: call(prompt(q, fr, [x for x in allidx if x != j[1]]), seed_of(*j, g)), jobs))
            full = res[0]["answer"]; dels = [r["answer"] for r in res[3:]]
            v = {"cf": metrics(full, p["golds"])["cover"], "dc": np.array([metrics(d, p["golds"])["cover"] for d in dels]), "ans": full}
            R = rules("ollama-qwen3-8b-think", g, v, p, np.array(p["bge"], float))
            jb = [("B", -1, 0)] + [("B", i, 0) for i in sorted({i for k in R for i in R[k]})]
            rb = list(ex.map(lambda j: call(prompt(q, fr, [x for x in allidx if x != j[1]]), seed_of(*j, g)), jb))
            row = {"question_group": g, "dataset": p["dataset"], "golds": p["golds"], "pool_size": m, "A_full": [r["answer"] for r in res[:3]], "A_dels": dels, "rules": R,
                   "B_full": rb[0]["answer"], "B_dels": {str(j[1]): r["answer"] for j, r in zip(jb[1:], rb[1:])},
                   "eval_count_mean": float(np.mean([r["eval_count"] or 0 for r in res + rb])), "thinking_chars_mean": float(np.mean([r["thinking_chars"] for r in res + rb])),
                   "not_stop": sum(r["done_reason"] != "stop" for r in res + rb), "empty": sum(not r["answer"] for r in res + rb), "calls": len(res) + len(rb)}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n"); stream.flush()
            print(f"[{pos}/{len(rows)}] {g} m={m} full={row['A_full']!r} harm={R['HARM']} {time.time()-t1:.0f}s total {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
