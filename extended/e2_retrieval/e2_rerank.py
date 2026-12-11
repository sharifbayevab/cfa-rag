"""E2: bge-reranker-v2-m3 over the BM25 top-100 (only the retrieved passages), top-10 pool in reranker order.
Also the retrieval report (gold-title recall, answerable fraction).  No gold passage is injected."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from rlib import jl
from cfa_lib import load_pools, normalize
from e6_lib import contains_any
from sentence_transformers import CrossEncoder
P = load_pools(); qs = json.load(open(HERE / "spark/topic_ids.json")); assert qs == sorted(P)
hits = {qs[r["topic"]]: r["hits"] for r in jl(HERE / "data/bm25_top100.jsonl")}
sc_path = HERE / "data/bge_scores_top100.json"
if sc_path.exists(): S = json.load(open(sc_path))
else:
    torch.manual_seed(0); dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device=dev, max_length=512); S = {}; t0 = time.time()
    for n, q in enumerate(qs, 1):
        S[q] = [float(x) for x in ce.predict([(P[q]["question"], f"{h['title']}: {h['text']}") for h in hits[q]], batch_size=50, show_progress_bar=False)]
        if n % 50 == 0: print(n, f"{time.time()-t0:.0f}s", flush=True)
    json.dump(S, open(sc_path, "w"))
tn = lambda t: " ".join(t.lower().split())
rep = []; out = open(HERE / "data/pools_ret.jsonl", "w")
for q in qs:
    p = P[q]; h = hits[q]; gold_titles = {tn(f["title"]) for f in p["fragments"] if f["is_gold"]}
    order = sorted(range(len(h)), key=lambda i: (-S[q][i], i))[:10]
    fr = [{"idx": n, "pid": h[i]["pid"], "title": h[i]["title"], "text": h[i]["text"], "bm25_rank": h[i]["rank"], "bge": S[q][i],
           "gold_title": tn(h[i]["title"]) in gold_titles} for n, i in enumerate(order)]
    ans = contains_any(p["golds"], fr)
    for f, a in zip(fr, ans): f["has_answer"] = bool(a > 0.5); f["is_gold"] = bool(f["gold_title"] or f["has_answer"])   # evidence status
    def trec(k, idxs=None):
        tt = {tn(h[i]["title"]) for i in (idxs if idxs is not None else range(k))}; return len(gold_titles & tt) / len(gold_titles)
    def arec(idxs): return float(contains_any(p["golds"], [h[i] for i in idxs]).max() > 0.5)
    rep.append({"q": q, "dataset": p["dataset"], "n_gold_titles": len(gold_titles), "title_recall_bm25@10": trec(10), "title_recall_bm25@20": trec(20), "title_recall_bm25@100": trec(100),
                "title_recall_pool": trec(0, order), "all_gold_titles_pool": float(trec(0, order) == 1.0), "any_gold_title_pool": float(trec(0, order) > 0),
                "answer_bm25@10": arec(range(10)), "answer_bm25@100": arec(range(100)), "answerable_pool": arec(order)})
    out.write(json.dumps({"question_group": q, "dataset": p["dataset"], "question": p["question"], "golds": p["golds"], "fragments": fr,
                          "gold_idxs": [f["idx"] for f in fr if f["is_gold"]]}, ensure_ascii=False) + "\n")
out.close()
summ = {}
for d in ("hotpotqa", "2wiki", "musique", "all"):
    rr = [r for r in rep if d == "all" or r["dataset"] == d]
    summ[d] = {k: round(float(np.mean([r[k] for r in rr])), 4) for k in rep[0] if k not in ("q", "dataset")}; summ[d]["n"] = len(rr)
meta = {"corpus": "DPR psgs_w100.tsv.gz", "hashes": open(HERE / "data/hashes.txt").read(), "bm25": "Anserini 1.0.0 fatjar, k1=0.9 b=0.4, top-100", "reranker": "BAAI/bge-reranker-v2-m3 max_length 512, sentence-transformers CrossEncoder",
        "device": "mps", "pool": "top-10 by reranker score, reranker order", "pools_sha256": hashlib.sha256((HERE / "data/pools_ret.jsonl").read_bytes()).hexdigest(), "summary": summ}
json.dump({"meta": meta, "per_question": rep}, open(HERE / "retrieval_report.json", "w"), indent=1)
for d, s in summ.items(): print(d, s)
