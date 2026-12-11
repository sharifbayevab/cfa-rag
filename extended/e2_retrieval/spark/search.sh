#!/bin/bash
# BM25 top-100 for the 450 questions and export of the retrieved passages. CPU only.
set -euo pipefail
R=~/cfa_ext; cd $R/e2
$R/dl/jdk21/bin/java -Xmx6g -cp $R/dl/anserini.jar io.anserini.search.SearchCollection -index $R/e2/index -topics topics.tsv -topicReader TsvString \
  -output run.bm25.top100.txt -bm25 -bm25.k1 0.9 -bm25.b 0.4 -hits 100 -threads 8 > search.log 2>&1
wc -l run.bm25.top100.txt
python3 - <<'PY'
import json, glob, os
R = os.path.expanduser("~/cfa_ext/e2")
need = {}; run = {}
for line in open(R + "/run.bm25.top100.txt"):
    t, _, pid, rank, score, _ = line.split()
    run.setdefault(t, []).append((pid, int(rank), float(score))); need[pid] = None
for f in sorted(glob.glob(R + "/coll/part*.jsonl")):
    for line in open(f):
        i = line.find('"id": "') + 7; pid = line[i:line.find('"', i)]
        if pid in need: need[pid] = json.loads(line)["contents"]
assert all(v is not None for v in need.values())
with open(R + "/bm25_top100.jsonl", "w") as out:
    for t in sorted(run, key=int):
        hits = []
        for pid, rank, score in sorted(run[t], key=lambda x: x[1]):
            title, text = need[pid].split("\n", 1); hits.append({"pid": pid, "rank": rank, "bm25": score, "title": title.strip('"'), "text": text})
        out.write(json.dumps({"topic": int(t), "hits": hits}, ensure_ascii=False) + "\n")
print("topics", len(run))
PY
sha256sum bm25_top100.jsonl run.bm25.top100.txt topics.tsv > hashes.txt; cat $R/dl/psgs_w100.sha256 >> hashes.txt; $R/dl/jdk21/bin/java -version 2>> hashes.txt; echo SEARCH_DONE
